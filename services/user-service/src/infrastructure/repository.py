"""
Solace-AI User Service - Repository Layer.

Repository abstractions and implementations for user data persistence.
Follows Repository pattern for separating domain logic from data access.

Architecture Layer: Infrastructure
Principles: Repository Pattern, Dependency Inversion, Interface Segregation
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Awaitable, Callable, Collection, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from typing import TYPE_CHECKING, Any, Literal
from uuid import UUID

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict
import structlog

from ..domain.entities import User, UserPreferences
from ..domain.erasure import ErasureRepeat, ErasureStatus
from ..domain.value_objects import CareAssignment, ClinicianContact, ConsentRecord, ConsentType, UserRole

if TYPE_CHECKING:
    import asyncpg

    from .mfa_repository import MFARepository
    from .oauth_account_repository import OAuthAccountRepository

logger = structlog.get_logger(__name__)


# --- Configuration ---


class RepositoryConfig(BaseSettings):
    """Repository configuration settings."""

    database_url: str = Field(
        default="postgresql://localhost:5432/solace_users",
        description="Database connection URL",
    )
    pool_size: int = Field(default=10, ge=1, le=100, description="Connection pool size")
    pool_timeout: int = Field(default=30, ge=1, description="Pool timeout in seconds")
    echo_sql: bool = Field(default=False, description="Echo SQL statements")
    use_postgres: bool = Field(
        default=False,
        description="Use PostgreSQL repositories",
    )
    db_schema: str = Field(default="public", description="PostgreSQL schema name")

    model_config = SettingsConfigDict(
        env_prefix="USER_REPO_",
        env_file=".env",
        extra="ignore",
    )


# --- Exceptions ---


class RepositoryError(Exception):
    """Base exception for repository errors."""
    pass


class EntityNotFoundError(RepositoryError):
    """Entity not found in repository."""

    def __init__(self, entity_type: str, entity_id: UUID | str) -> None:
        self.entity_type = entity_type
        self.entity_id = entity_id
        super().__init__(f"{entity_type} with ID {entity_id} not found")


class DuplicateEntityError(RepositoryError):
    """Duplicate entity in repository."""

    def __init__(self, entity_type: str, identifier: str) -> None:
        self.entity_type = entity_type
        self.identifier = identifier
        super().__init__(f"{entity_type} with identifier {identifier} already exists")


class AddressNotAdmitted(RepositoryError):
    """The address of a new account is not on the list of those that may register (WS-14.F7)."""

    def __init__(self) -> None:
        super().__init__("The address may not register")


class ConcurrencyError(RepositoryError):
    """Optimistic concurrency violation."""

    def __init__(
        self,
        entity_type: str,
        entity_id: UUID | str,
        expected_version: int,
        actual_version: int,
    ) -> None:
        self.entity_type = entity_type
        self.entity_id = entity_id
        self.expected_version = expected_version
        self.actual_version = actual_version
        super().__init__(
            f"Concurrency conflict for {entity_type} {entity_id}: "
            f"expected version {expected_version}, found {actual_version}"
        )


# --- Abstract Repositories ---


@dataclass(frozen=True)
class ExternalIdentity:
    """An account at another provider that signs in to one of ours. ``subject`` names a person: it is not printed."""

    provider: str
    subject: str = field(repr=False)


class UserRepository(ABC):
    """
    Abstract repository for user persistence.

    Defines contract for user data access operations.
    Implementations may use different storage backends
    (PostgreSQL, MongoDB, etc.). For testing, use InMemory repos from tests/fixtures.py.
    """

    @abstractmethod
    async def save(self, user: User) -> User:
        """
        Save a new user.

        Args:
            user: User entity to save

        Returns:
            Saved user with any generated fields

        Raises:
            DuplicateEntityError: If email already exists
        """
        pass

    @abstractmethod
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
        """
        Save a new user, their preferences and their link to an external identity: all are stored, or nothing (MVP-106).

        Call it inside ``acting_as_user(user.user_id)``: preferences are under per-user RLS.

        Args:
            user: User entity to save
            preferences: The new user's preferences
            preferences_repository: Where an in-memory implementation stores the preferences.
                SQL implementations write both rows in one transaction and ignore it.
            external_identity: The identity that signs in to the new account, if there is one
            oauth_account_repository: Stores that link; needed with ``external_identity``
            admitted_only: Store it only if an operator admitted the address (WS-14.F7). The refusal costs as much as the
                one of a known address, so its time does not tell who is on the list

        Returns:
            Saved user

        Raises:
            AddressNotAdmitted: With ``admitted_only``: the address is not on the list, whether or not it is known
            DuplicateEntityError: If email already exists
            OAuthSubjectAlreadyLinked: If the external identity has an account
        """
        pass

    @abstractmethod
    async def get_by_id(self, user_id: UUID) -> User | None:
        """
        Get user by ID.

        Args:
            user_id: User identifier

        Returns:
            User entity or None if not found
        """
        pass

    @abstractmethod
    async def get_by_email(self, email: str) -> User | None:
        """
        Get user by email address.

        Args:
            email: User email (case-insensitive)

        Returns:
            User entity or None if not found
        """
        pass

    # One method per kind of change, and none takes a User (WS-14.F2): a caller cannot hand over a column it
    # only read, so it cannot undo a change that another request made since that read. Each is one statement
    # that checks the stored row, and none but ``anonymize`` changes a deleted row.

    @abstractmethod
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
        """
        Write the given profile columns; None leaves a column as it is. The caller validates the values. An empty
        ``phone_number`` removes the stored one.

        Returns:
            The stored user

        Raises:
            EntityNotFoundError: If the user does not exist or is deleted
        """
        pass

    @abstractmethod
    async def replace_password_hash(self, user_id: UUID, *, old_hash: str, new_hash: str) -> bool:
        """
        Store ``new_hash`` if ``old_hash`` is still the stored one and the account is not suspended, inactive
        or deleted. For the same password in another form: a new password takes ``change_password``.

        Returns:
            True if written, False if refused
        """
        pass

    @abstractmethod
    async def change_password(
        self, user_id: UUID, *, old_hash: str, new_hash: str, oauth_account_repository: OAuthAccountRepository,
    ) -> int | None:
        """
        Store a new password as ``replace_password_hash`` does, and delete the links to external accounts: both or neither
        (WS-08.F5). Somebody who held the account for a moment may have made one, and it signs in without the password.

        Args:
            user_id: User identifier
            old_hash: The hash that the current password was checked against
            new_hash: New password (pre-hashed)
            oauth_account_repository: Deletes the links in the same transaction

        Returns:
            Number of links deleted, or None if refused

        Raises:
            RepositoryError: The database refused a statement. The text quotes nothing.
        """
        pass

    @abstractmethod
    async def reset_password(self, user_id: UUID, new_hash: str, *, conn: asyncpg.Connection | None = None) -> bool:
        """
        Store the password that the owner of the inbox chose (MVP-099): it lifts a lockout and verifies the address.

        A PENDING_VERIFICATION account becomes ACTIVE, any other status stays. The caller has checked the proof, and deletes
        the links to external accounts in the same transaction (WS-08.F5).

        Args:
            user_id: User identifier
            new_hash: New password (pre-hashed)
            conn: Joins the open transaction of the caller, who then handles a database error

        Returns:
            True if written, False if the user does not exist or is deleted
        """
        pass

    @abstractmethod
    async def close_credentials(
        self, user_id: UUID, unusable_hash: str | None, *, mfa_repository: MFARepository,
        oauth_account_repository: OAuthAccountRepository,
    ) -> dict[str, int] | None:
        """
        Replace the password, and delete the second factor with its recovery codes and the links to external accounts: all
        or none (WS-03.F7, WS-08.F4).

        For an operator who has to take credentials away that somebody else may have. The status, a lockout and the
        verified address stay as they are.

        Args:
            user_id: User identifier
            unusable_hash: The hash of a password that nobody knows; None leaves the password as it is
            mfa_repository: Deletes the factor in the same transaction
            oauth_account_repository: Deletes the links in the same transaction

        Returns:
            Number of rows deleted by store, ``identity_mfa`` and ``oauth_accounts``, or None if the user does not exist or
            is deleted

        Raises:
            RepositoryError: The database refused a statement. The text quotes nothing.
        """
        pass

    @abstractmethod
    async def mark_email_verified(self, user_id: UUID) -> User:
        """
        Mark the email address verified; a PENDING_VERIFICATION account becomes ACTIVE, any other status stays.

        Returns:
            The stored user

        Raises:
            EntityNotFoundError: If the user does not exist or is deleted
        """
        pass

    @abstractmethod
    async def record_login_failure(self, user_id: UUID, *, max_attempts: int, lockout: timedelta) -> int | None:
        """
        Count a failed login, and lock the account for ``lockout`` from ``max_attempts`` failures on.

        A failure while the lock is active changes neither the count nor the lock. The first failure after the
        lock has expired starts a new count.

        Returns:
            The failures counted so far, or None if the user does not exist or is deleted
        """
        pass

    @abstractmethod
    async def record_login_success(self, user_id: UUID) -> bool:
        """
        Reset the failed login counter and set the last login time.

        Returns:
            True if written, False if the account is locked, suspended, inactive or deleted, or does not exist
        """
        pass

    @abstractmethod
    async def anonymize(self, user_id: UUID, *, conn: asyncpg.Connection | None = None) -> bool:
        """
        Scrub the user's personal data and mark the row deleted, as ``User.soft_delete`` defines it (GDPR erasure).

        Whatever is stored is scrubbed, also on a row that is deleted already; that row keeps its deletion and
        update times.

        Args:
            user_id: User identifier
            conn: Joins the open transaction of the caller, who then handles a database error

        Returns:
            True if the row exists
        """
        pass

    @abstractmethod
    async def anonymize_with_links(
        self, user_id: UUID, *, oauth_account_repository: OAuthAccountRepository | None = None,
        mfa_repository: MFARepository | None = None,
    ) -> dict[str, int] | None:
        """
        ``anonymize``, and then delete the user's links to external accounts and their second factor: all or none.

        For an erasure without a request; ``ErasureRequestRepository.finalize`` does the same for one with a request.

        Returns:
            Number of rows deleted by store, ``oauth_accounts`` and ``identity_mfa``, for each repository given; None if
            the row does not exist

        Raises:
            RepositoryError: The database refused a statement. The text quotes nothing.
        """
        pass

    @abstractmethod
    async def delete(self, user_id: UUID) -> bool:
        """
        Delete a user by ID (hard delete).

        Args:
            user_id: User identifier

        Returns:
            True if deleted, False if not found
        """
        pass

    @abstractmethod
    async def list_users(
        self,
        limit: int = 100,
        offset: int = 0,
        include_deleted: bool = False,
    ) -> list[User]:
        """
        List users with pagination.

        Args:
            limit: Maximum users to return
            offset: Number of users to skip
            include_deleted: Include soft-deleted users

        Returns:
            List of users
        """
        pass

    @abstractmethod
    async def count(self, include_deleted: bool = False) -> int:
        """
        Count total users.

        Args:
            include_deleted: Include soft-deleted users

        Returns:
            Total count
        """
        pass

    @abstractmethod
    async def find_on_call_clinicians(self) -> list[User]:
        """
        Find all clinicians currently on-call for crisis notifications.

        Returns:
            List of on-call clinician users with contact information.
        """
        pass

    @abstractmethod
    async def find_by_role(self, role: str, active_only: bool = True) -> list[User]:
        """
        Find users by role.

        Args:
            role: User role to filter by
            active_only: Only return active accounts

        Returns:
            List of users with the specified role.
        """
        pass

    @abstractmethod
    async def assign_patient_to_clinician(
        self, clinician_id: UUID, patient_id: UUID,
    ) -> bool:
        """
        Assign a patient to a clinician.

        Returns:
            True if they are assigned now, False if one of the accounts does not exist or is deleted
        """
        pass

    @abstractmethod
    async def delete_assignments_for_user(self, user_id: UUID) -> int:
        """Delete ALL clinician<->patient assignment rows referencing a user.

        GDPR Art. 17 / REV-17: the ``clinician_patient_assignments`` table encodes
        a therapeutic patient<->clinician relationship (special-category health
        data by inference) keyed on ``user_id``. Because the users row is
        soft-deleted (retained) rather than hard-deleted, the ON DELETE CASCADE
        never fires, so erasure must remove these rows explicitly. Deletes rows
        where the user is EITHER the patient OR the clinician. Returns the count.
        """
        pass

    @abstractmethod
    async def unassign_patient_from_clinician(
        self, clinician_id: UUID, patient_id: UUID,
    ) -> bool:
        """Remove a patient assignment from a clinician."""
        pass

    @abstractmethod
    async def list_assignments(
        self, *, clinician_id: UUID | None = None, patient_id: UUID | None = None, limit: int, offset: int = 0,
    ) -> list[CareAssignment]:
        """The assignments of a clinician or of a patient, the oldest first. One of the two is given."""
        pass

    @abstractmethod
    async def is_patient_assigned_to_clinician(
        self, clinician_id: UUID, patient_id: UUID,
    ) -> bool:
        """Check if a specific patient is assigned to a specific clinician."""
        pass

    @abstractmethod
    async def get_assigned_patients(self, clinician_id: UUID) -> list[UUID]:
        """Get all patient IDs assigned to a clinician."""
        pass

    @abstractmethod
    async def get_assigned_clinician(self, patient_id: UUID) -> UUID | None:
        """Get the clinician assigned to a patient, if any."""
        pass

    @abstractmethod
    async def list_on_call_roster(self) -> list[ClinicianContact]:
        """
        The on-call roster: ACTIVE, undeleted clinicians who are on call, primaries before backups.

        A failed read raises; it never looks like an empty roster (MVP-103).
        """
        pass

    @abstractmethod
    async def list_care_team(self, patient_id: UUID) -> list[ClinicianContact]:
        """
        The ACTIVE, undeleted clinicians assigned to a patient, primaries before backups.

        A failed read raises; it never looks like an empty care team (MVP-103).
        """
        pass

    @abstractmethod
    async def set_on_call_flags(self, user_id: UUID, *, on_call: bool, backup: bool) -> bool:
        """
        Write the on-call and backup flags together (MVP-105). Someone off call is never a backup.

        The caller checks the role.

        Returns:
            True if written, False if the user does not exist or is deleted
        """
        pass


class UserPreferencesRepository(ABC):
    """
    Abstract repository for user preferences persistence.

    Defines contract for preferences data access operations.
    """

    @abstractmethod
    async def save(self, preferences: UserPreferences) -> UserPreferences:
        """
        Store the first preferences of a user. If there are any already, they stay as they are.

        Args:
            preferences: Preferences entity to save

        Returns:
            The stored preferences

        Raises:
            EntityNotFoundError: If the user does not exist or is deleted
        """
        pass

    @abstractmethod
    async def get_by_user_id(self, user_id: UUID) -> UserPreferences | None:
        """
        Get preferences for a user.

        Args:
            user_id: User identifier

        Returns:
            Preferences entity or None
        """
        pass

    @abstractmethod
    async def update(self, user_id: UUID, changes: Mapping[str, Any]) -> UserPreferences:
        """
        Write the given fields of existing preferences and no other (WS-14.F5). It takes no entity: a caller cannot
        hand over a field it only read, so it cannot undo a change that another request made since that read.

        Args:
            user_id: User identifier
            changes: The new values by field name, already validated by the caller

        Returns:
            The stored preferences

        Raises:
            EntityNotFoundError: If the user has no preferences
            ValueError: If a name is not a field that can change
        """
        pass

    @abstractmethod
    async def delete(self, user_id: UUID) -> bool:
        """
        Delete preferences for a user.

        Args:
            user_id: User identifier

        Returns:
            True if deleted, False if not found
        """
        pass


class ConsentRepository(ABC):
    """
    Abstract repository for consent records persistence.

    Defines contract for consent audit trail operations.
    Consent records are immutable - only append operations.
    """

    @abstractmethod
    async def save(self, consent: ConsentRecord) -> ConsentRecord:
        """
        Save a consent record.

        The store sets ``granted_at``, by which every reader orders the records: later than every record of this user and
        type that is stored already (WS-14.F5). The time that ``consent`` brings is not used.

        Args:
            consent: Consent record to save

        Returns:
            The stored consent record, with its time

        Raises:
            EntityNotFoundError: If the user does not exist or is deleted
        """
        pass

    @abstractmethod
    async def get_by_user_id(self, user_id: UUID) -> list[ConsentRecord]:
        """
        Get all consent records for a user.

        Args:
            user_id: User identifier

        Returns:
            List of consent records, ordered by timestamp; of two with the same one the revocation comes last
        """
        pass

    @abstractmethod
    async def get_by_id(self, consent_id: UUID) -> ConsentRecord | None:
        """
        Get consent record by ID.

        Args:
            consent_id: Consent record identifier

        Returns:
            Consent record or None
        """
        pass

    @abstractmethod
    async def has_active_consent(self, user_id: UUID, consent_type: ConsentType) -> bool:
        """
        Whether the user's latest record of this type grants consent.

        Call it inside ``acting_as_user(user_id)``: consent is under per-user RLS. Without a record, or when a
        grant and a revocation carry the same timestamp, the answer is False.
        """
        pass


# --- Repository Factory ---


AccountTokenPurpose = Literal["email_verification", "account_setup"]


class AccountTokenRepository(ABC):
    """
    Abstract repository for one-time account tokens (MVP-230).

    Only the sha256 of a token is ever stored; ``issue`` returns the raw token once, for the emailed or
    printed link. A token works once, for its own purpose, until it expires.
    """

    @abstractmethod
    async def issue(self, user_id: UUID, purpose: AccountTokenPurpose, ttl: timedelta) -> str:
        """
        Create a token for the user that is valid for ``ttl``.

        Returns:
            The raw token. It is not stored and cannot be read back.

        Raises:
            EntityNotFoundError: If the user does not exist or is deleted
        """
        pass

    @abstractmethod
    async def consume(self, token: str, purpose: str, *, user_id: UUID | None = None) -> UUID | None:
        """
        Use a token up, atomically: of several concurrent calls at most one gets the user id.

        Args:
            token: Raw token
            purpose: Purpose the token must have been issued for
            user_id: When given, a token of another user is refused and stays usable

        Returns:
            The token's user id, or None for an unknown, used, expired or refused token
        """
        pass

    @abstractmethod
    async def complete_account_setup(
        self,
        token: str,
        password_hash: str,
        *,
        roles: Collection[UserRole],
        user_repository: UserRepository,
    ) -> UUID | None:
        """
        Use an ``account_setup`` token up and store the password it sets, both or neither (WS-14.F1).

        Only the password hash and the update time are written, so a change made to the account in between is
        kept. After a refusal or a failure the token still works. Of several concurrent calls at most one gets
        the user id.

        Args:
            token: Raw token
            password_hash: New password (pre-hashed)
            roles: The account must have one of these roles, be ACTIVE and not be deleted
            user_repository: Store of the account; a database implementation writes the row itself

        Returns:
            The user id, or None for an unknown, used or expired token or a refused account

        Raises:
            RepositoryError: The database refused a statement. The text quotes neither the token nor the hash.
        """
        pass

    @abstractmethod
    async def complete_email_verification(
        self,
        token: str,
        *,
        user_id: UUID | None = None,
        user_repository: UserRepository,
    ) -> tuple[UUID, bool] | None:
        """
        Use an ``email_verification`` token up and mark the address verified, both or neither (WS-14.F2).

        The account changes as in ``UserRepository.mark_email_verified``. After a refusal or a failure the token
        still works. Of several concurrent calls at most one verifies the address.

        Args:
            token: Raw token
            user_id: When given, a token of another user is refused
            user_repository: Store of the account; a database implementation writes the row itself

        Returns:
            The user id and True, or False instead if the address was verified already; None for an unknown, used,
            expired or refused token or a deleted account

        Raises:
            RepositoryError: The database refused a statement. The text quotes neither the token nor the row.
        """
        pass

    @abstractmethod
    async def revoke(self, user_id: UUID, purpose: AccountTokenPurpose) -> int:
        """
        Make the user's unused tokens of this purpose unusable.

        Returns:
            Number of tokens revoked
        """
        pass

    @abstractmethod
    async def delete_for_user(self, user_id: UUID) -> int:
        """
        Delete every token row of the user, used or not (GDPR erasure).

        Returns:
            Number of rows deleted
        """
        pass


class ErasureRequestRepository(ABC):
    """
    Abstract repository for erasure requests and what each service reported (MVP-029).

    The rows outlive the user and are kept like audit rows (D-24): ids, a reason code, service and store names,
    counts and times, never free text.
    """

    @abstractmethod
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
        """
        The last step of an erasure: anonymise the user, delete the links to external accounts and the second factor, store
        the request and publish ``user.deleted``, all or none.

        A database implementation locks the account first, and erases once more what a request that was still running
        stored after the store erase. Without expected services the request is complete at once.

        Args:
            user_id: The user
            request_id: Id of the new request
            reason: A reason code of at most 32 characters
            local_stores: Rows that this service erased, per store. The rows that are erased here are added to it, so
                it is right only after a success
            expected_services: The services that must report
            publish: Captures the event on the connection it gets; its error undoes everything
            user_repository: Store of the account
            oauth_account_repository: When given, ``local_stores`` gets ``oauth_accounts``, also for 0 links. An
                in-memory implementation deletes the links there; SQL implementations delete the rows themselves
            mfa_repository: The same for the second factor and the store ``identity_mfa``

        Returns:
            False if the user does not exist or is deleted; nothing is written or published then

        Raises:
            RepositoryError: The database refused a statement. The text quotes nothing.
        """
        pass

    @abstractmethod
    async def record_completion(
        self, request_id: UUID, service_name: str, stores: Mapping[str, int], completed_at: datetime,
    ) -> ErasureStatus | None:
        """
        Store that a service erased the user, and mark the request complete with the last expected one.

        The first report of a service is kept. One of a service that the request does not expect is not stored.

        Returns:
            The status after this report, or None for an unknown request

        Raises:
            RepositoryError: The database refused a statement. The text quotes nothing.
        """
        pass

    @abstractmethod
    async def get_status(self, request_id: UUID) -> ErasureStatus | None:
        """The status of a request, or None if it is unknown. The caller checks who may see it."""
        pass

    @abstractmethod
    async def due_repeats(self, delays: Sequence[timedelta], *, finished_since: datetime) -> list[ErasureRepeat]:
        """
        The requests whose next repeat is due, oldest first (WS-14.F3).

        One whose last ``user.deleted`` is still to be sent, or was sent less than the first delay ago, is not due: the
        repeats are for what the other services stored after they erased.

        Args:
            delays: When the first, second, ... repeat is due, counted from the request; no further one follows
            finished_since: Leaves out the requests that were complete before this time

        Raises:
            RepositoryError: The database refused a statement. The text quotes nothing.
        """
        pass

    @abstractmethod
    async def unconfirmed(self, age: timedelta) -> list[UUID]:
        """
        The requests older than ``age`` that some service has not confirmed, oldest first (WS-04.F6).

        Raises:
            RepositoryError: The database refused a statement. The text quotes nothing.
        """
        pass

    @abstractmethod
    async def record_repeat(
        self, repeat: ErasureRepeat, *, gap: timedelta, publish: Callable[[Any], Awaitable[None]],
    ) -> bool:
        """
        Count the repeat and publish it, both or neither.

        Of two callers with the same repeat the second waits, and publishes only if the first failed.

        Args:
            repeat: One of ``due_repeats``
            gap: The least time since the last ``user.deleted`` was sent
            publish: Captures the event on the connection it gets; its error undoes the count

        Returns:
            False if this repeat was counted before, or the last event is not sent for that long; nothing is
            published then

        Raises:
            RepositoryError: The database refused a statement. The text quotes nothing.
        """
        pass


class RepositoryFactory:
    """
    Factory for creating repository instances.

    With ``config.use_postgres`` it builds the PostgreSQL repositories, which share the service's one
    ``"default"`` pool (ConnectionPoolManager, R-02.8); otherwise every getter raises ``RepositoryError``.
    Uses singleton pattern for repository instances.
    """

    def __init__(self, config: RepositoryConfig | None = None) -> None:
        self._config = config or RepositoryConfig()
        self._user_repo: UserRepository | None = None
        self._prefs_repo: UserPreferencesRepository | None = None
        self._consent_repo: ConsentRepository | None = None

    def _require_postgres(self) -> None:
        if not self._config.use_postgres:
            raise RepositoryError(
                "PostgreSQL is required. For tests, use InMemory repos from tests/fixtures.py"
            )

    def get_user_repository(self) -> UserRepository:
        """Get or create user repository."""
        if self._user_repo is None:
            self._require_postgres()
            from .postgres_repository import PostgresUserRepository
            self._user_repo = PostgresUserRepository(schema=self._config.db_schema)
            logger.info("user_repository_created", type="postgres")
        return self._user_repo

    def get_preferences_repository(self) -> UserPreferencesRepository:
        """Get or create preferences repository."""
        if self._prefs_repo is None:
            self._require_postgres()
            from .postgres_repository import PostgresUserPreferencesRepository
            self._prefs_repo = PostgresUserPreferencesRepository(schema=self._config.db_schema)
            logger.info("preferences_repository_created", type="postgres")
        return self._prefs_repo

    def get_consent_repository(self) -> ConsentRepository:
        """Get or create consent repository."""
        if self._consent_repo is None:
            self._require_postgres()
            from .postgres_repository import PostgresConsentRepository
            self._consent_repo = PostgresConsentRepository(schema=self._config.db_schema)
            logger.info("consent_repository_created", type="postgres")
        return self._consent_repo

    def reset(self) -> None:
        """Reset all repositories (for testing)."""
        self._user_repo = None
        self._prefs_repo = None
        self._consent_repo = None


# --- Module-Level Singleton ---


_factory: RepositoryFactory | None = None


def get_repository_factory(config: RepositoryConfig | None = None) -> RepositoryFactory:
    """
    Get singleton repository factory.

    Args:
        config: Optional configuration (only used on first call)

    Returns:
        Repository factory instance
    """
    global _factory
    if _factory is None:
        _factory = RepositoryFactory(config)
    return _factory


def reset_repositories() -> None:
    """Reset all repositories (for testing)."""
    global _factory
    _factory = None
