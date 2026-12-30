"""
Test fixtures for User Service repository layer.

Contains in-memory repository implementations for use in tests only.
These are NOT suitable for production - data is lost on restart.
"""
from __future__ import annotations

import asyncio
import hashlib
import secrets
from collections.abc import AsyncIterator, Awaitable, Callable, Collection, Mapping, Sequence
from contextlib import asynccontextmanager
from dataclasses import replace
from datetime import datetime, timedelta, timezone
from typing import Any
from uuid import UUID

import structlog

from src.domain.entities import User, UserPreferences
from src.domain.erasure import ErasureRepeat, ErasureStatus, ServiceCompletion
from src.domain.value_objects import (
    UserRole,
    AccountStatus,
    CareAssignment,
    ClinicianContact,
    ConsentRecord,
    ConsentType,
)
from src.infrastructure.repository import (
    AccountTokenRepository,
    AddressNotAdmitted,
    UserRepository,
    UserPreferencesRepository,
    ConsentRepository,
    DuplicateEntityError,
    EntityNotFoundError,
    ErasureRequestRepository,
)

logger = structlog.get_logger(__name__)

_USABLE = (AccountStatus.ACTIVE, AccountStatus.PENDING_VERIFICATION)


def _now() -> datetime:
    return datetime.now(timezone.utc)  # a function, as ``update_profile`` has a parameter named ``timezone``


class InMemoryUserRepository(UserRepository):
    """
    In-memory user repository for testing.

    NOT suitable for production - data is lost on restart.
    Thread-safe using asyncio locks.
    """

    def __init__(self) -> None:
        self._users: dict[UUID, User] = {}
        self._users_by_email: dict[str, UUID] = {}
        self._assignments: dict[UUID, set[UUID]] = {}  # clinician_id -> set of patient_ids
        self._backup: set[UUID] = set()  # users.is_backup, which the User entity does not carry
        self.admitted: set[str] = set()  # the addresses of registration_admissions, which holds blind indexes only
        self._lock = asyncio.Lock()

    async def save(self, user: User) -> User:
        """Save a new user."""
        async with self._lock:
            email_lower = user.email.lower()
            if email_lower in self._users_by_email:
                raise DuplicateEntityError("User", user.email)

            self._users[user.user_id] = user
            self._users_by_email[email_lower] = user.user_id

            logger.debug("user_saved", user_id=str(user.user_id))
            return user

    async def save_with_preferences(
        self,
        user: User,
        preferences: UserPreferences,
        *,
        preferences_repository: UserPreferencesRepository,
        external_identity: Any = None,
        oauth_account_repository: Any = None,
        admitted_only: bool = False,
    ) -> User:
        """Save a new user, their preferences and their link; a failure of a later part removes the others again."""
        if admitted_only and user.email.lower() not in self.admitted:
            raise AddressNotAdmitted
        saved = await self.save(user)
        try:
            await preferences_repository.save(preferences)
            if external_identity is not None:
                await oauth_account_repository.link(
                    user.user_id, external_identity.provider, external_identity.subject, conn=object())
        except BaseException:
            await preferences_repository.delete(user.user_id)
            await self.delete(user.user_id)
            raise
        return saved

    async def get_by_id(self, user_id: UUID) -> User | None:
        """Get a copy of the user by ID, so a later change of the stored row does not show in it."""
        user = self._users.get(user_id)
        if user and user.deleted_at is None:
            return user.model_copy()
        return None

    async def get_by_email(self, email: str) -> User | None:
        """Get user by email."""
        user_id = self._users_by_email.get(email.lower())
        if user_id:
            return await self.get_by_id(user_id)
        return None

    def _live(self, user_id: UUID) -> User | None:
        """The stored row itself (not a copy), unless it is deleted."""
        user = self._users.get(user_id)
        return user if user is not None and user.deleted_at is None else None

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
        """Write the given profile columns."""
        given = {
            "display_name": display_name, "timezone": timezone, "locale": locale, "avatar_url": avatar_url, "bio": bio,
            "phone_number": phone_number,
        }
        async with self._lock:
            user = self._live(user_id)
            if user is None:
                raise EntityNotFoundError("User", user_id)
            for name, value in given.items():
                if value is not None:
                    setattr(user, name, None if name == "phone_number" and not value else value)
            user.updated_at = _now()
            return user.model_copy()

    async def replace_password_hash(self, user_id: UUID, *, old_hash: str, new_hash: str) -> bool:
        """Replace the password hash if it is still ``old_hash`` and the account is usable."""
        async with self._lock:
            user = self._live(user_id)
            if user is None or user.password_hash != old_hash or user.status not in _USABLE:
                return False
            user.password_hash = new_hash
            user.updated_at = _now()
            return True

    async def change_password(
        self, user_id: UUID, *, old_hash: str, new_hash: str, oauth_account_repository: Any,
    ) -> int | None:
        """Replace the password hash, then delete the links; both or neither."""
        if self._live(user_id) is None:
            return None
        async with self.all_or_nothing(user_id, oauth_account_repository):
            if not await self.replace_password_hash(user_id, old_hash=old_hash, new_hash=new_hash):
                return None
            return await oauth_account_repository.delete_for_user(user_id)

    async def reset_password(self, user_id: UUID, new_hash: str, *, conn: Any = None) -> bool:
        """Store the new password, unlock the account and mark the address verified."""
        async with self._lock:
            user = self._live(user_id)
            if user is None:
                return False
            user.password_hash = new_hash
            user.login_attempts, user.locked_until = 0, None
            user.email_verified, user.email_verification_token = True, None
            if user.status == AccountStatus.PENDING_VERIFICATION:
                user.status = AccountStatus.ACTIVE
            user.updated_at = _now()
            return True

    async def close_credentials(
        self, user_id: UUID, unusable_hash: str | None, *, mfa_repository: Any, oauth_account_repository: Any,
    ) -> dict[str, int] | None:
        """Delete the second factor and the links, then replace the password: a deletion that fails leaves all three."""
        user = self._live(user_id)
        if user is None:
            return None
        async with self.all_or_nothing(user_id, oauth_account_repository, mfa_repository):
            deleted = {"identity_mfa": await mfa_repository.delete_for_user(user_id),
                       "oauth_accounts": await oauth_account_repository.delete_for_user(user_id)}
            async with self._lock:
                user.password_hash, user.updated_at = unusable_hash or user.password_hash, _now()
        return deleted

    async def mark_email_verified(self, user_id: UUID) -> User:
        """Mark the email address verified; only a pending account becomes active."""
        async with self._lock:
            user = self._live(user_id)
            if user is None:
                raise EntityNotFoundError("User", user_id)
            user.email_verified = True
            user.email_verification_token = None
            if user.status == AccountStatus.PENDING_VERIFICATION:
                user.status = AccountStatus.ACTIVE
            user.updated_at = _now()
            return user.model_copy()

    async def record_login_failure(self, user_id: UUID, *, max_attempts: int, lockout: timedelta) -> int | None:
        """Count a failed login, and lock the account from ``max_attempts`` failures on."""
        async with self._lock:
            user = self._live(user_id)
            if user is None:
                return None
            if user.is_locked():
                return user.login_attempts
            if user.lock_expired():
                user.login_attempts, user.locked_until = 0, None
            user.login_attempts += 1
            if user.login_attempts >= max_attempts:
                user.locked_until = _now() + lockout
            user.updated_at = _now()
            return user.login_attempts

    async def record_login_success(self, user_id: UUID) -> bool:
        """Reset the failed login counter, unless the account was locked or stopped."""
        async with self._lock:
            user = self._live(user_id)
            if user is None or user.status not in _USABLE or user.is_locked():
                return False
            user.login_attempts = 0
            user.locked_until = None
            user.last_login = user.updated_at = _now()
            return True

    async def anonymize(self, user_id: UUID, *, conn: Any = None) -> bool:
        """Scrub the user's personal data; a row that is deleted already keeps its times."""
        async with self._lock:
            user = self._users.get(user_id)
            if user is None:
                return False
            times = (user.deleted_at, user.updated_at)
            self._users_by_email.pop(user.email.lower(), None)
            self.admitted.discard(user.email.lower())
            user.soft_delete()
            if times[0] is not None:
                user.deleted_at, user.updated_at = times
            self._users_by_email[user.email.lower()] = user_id
            self._backup.discard(user_id)
            return True

    @asynccontextmanager
    async def all_or_nothing(self, user_id: UUID, oauth_accounts: Any, mfa_factors: Any = None) -> AsyncIterator[None]:
        """If the block fails, put the user's row, the links and the factor back, as the rollback of a transaction does."""
        row, on_backup = self._users[user_id].model_copy(), user_id in self._backup
        links = dict(getattr(oauth_accounts, "_links", {}))
        factors, recovery = dict(getattr(mfa_factors, "_factors", {})), dict(getattr(mfa_factors, "_recovery", {}))
        try:
            yield
        except BaseException:
            await self.overwrite(row)
            if on_backup:
                self._backup.add(user_id)
            if links:
                oauth_accounts._links = links
            if factors:
                mfa_factors._factors, mfa_factors._recovery = factors, recovery
            raise

    async def anonymize_with_links(
        self, user_id: UUID, *, oauth_account_repository: Any = None, mfa_repository: Any = None,
    ) -> dict[str, int] | None:
        """Scrub the user, then delete the second factor and the links; all or none."""
        if user_id not in self._users:
            return None
        async with self.all_or_nothing(user_id, oauth_account_repository, mfa_repository):
            await self.anonymize(user_id)
            return {store: await repository.delete_for_user(user_id, conn=object()) for store, repository in (
                ("identity_mfa", mfa_repository), ("oauth_accounts", oauth_account_repository)) if repository is not None}

    async def delete(self, user_id: UUID) -> bool:
        """Delete a user by ID (hard delete)."""
        async with self._lock:
            if user_id not in self._users:
                return False

            user = self._users[user_id]
            del self._users_by_email[user.email.lower()]
            del self._users[user_id]

            logger.debug("user_deleted", user_id=str(user_id))
            return True

    async def list_users(
        self,
        limit: int = 100,
        offset: int = 0,
        include_deleted: bool = False,
    ) -> list[User]:
        """List users with pagination."""
        if include_deleted:
            users = list(self._users.values())
        else:
            users = [u for u in self._users.values() if u.deleted_at is None]

        users.sort(key=lambda u: u.created_at, reverse=True)
        return users[offset : offset + limit]

    async def count(self, include_deleted: bool = False) -> int:
        """Count total users."""
        if include_deleted:
            return len(self._users)
        return len([u for u in self._users.values() if u.deleted_at is None])

    async def find_on_call_clinicians(self) -> list[User]:
        """Find all clinicians currently on-call for crisis notifications."""
        return [
            user for user in self._users.values()
            if user.deleted_at is None
            and user.status == AccountStatus.ACTIVE
            and user.role == UserRole.CLINICIAN
            and user.is_on_call
        ]

    async def find_by_role(self, role: str, active_only: bool = True) -> list[User]:
        """Find users by role."""
        try:
            role_enum = UserRole(role)
        except ValueError:
            return []

        users = [
            user for user in self._users.values()
            if user.role == role_enum
            and user.deleted_at is None
        ]

        if active_only:
            users = [u for u in users if u.status == AccountStatus.ACTIVE]

        return users

    async def assign_patient_to_clinician(
        self, clinician_id: UUID, patient_id: UUID,
    ) -> bool:
        """Assign a patient to a clinician."""
        async with self._lock:
            if clinician_id not in self._assignments:
                self._assignments[clinician_id] = set()
            self._assignments[clinician_id].add(patient_id)
            return True

    async def list_assignments(
        self, *, clinician_id: UUID | None = None, patient_id: UUID | None = None, limit: int, offset: int = 0,
    ) -> list[CareAssignment]:
        """The assignments of a clinician or of a patient. The order here is that of the ids: no time is kept."""
        found = sorted((c, p) for c, patients in self._assignments.items() for p in patients
                       if c == clinician_id or (clinician_id is None and p == patient_id))
        return [CareAssignment(c, p, datetime(2026, 1, 1, tzinfo=timezone.utc)) for c, p in found[offset:offset + limit]]

    async def delete_assignments_for_user(self, user_id: UUID) -> int:
        """Delete ALL assignment rows referencing the user (clinician OR patient)."""
        async with self._lock:
            removed = 0
            # User as clinician: drop the whole entry.
            if user_id in self._assignments:
                removed += len(self._assignments.pop(user_id))
            # User as patient: discard from every remaining clinician's set.
            for patients in self._assignments.values():
                if user_id in patients:
                    patients.discard(user_id)
                    removed += 1
            return removed

    async def unassign_patient_from_clinician(
        self, clinician_id: UUID, patient_id: UUID,
    ) -> bool:
        """Remove a patient assignment from a clinician."""
        async with self._lock:
            patients = self._assignments.get(clinician_id)
            if patients and patient_id in patients:
                patients.discard(patient_id)
                return True
            return False

    async def is_patient_assigned_to_clinician(
        self, clinician_id: UUID, patient_id: UUID,
    ) -> bool:
        """Check if a specific patient is assigned to a specific clinician."""
        patients = self._assignments.get(clinician_id, set())
        return patient_id in patients

    async def get_assigned_patients(self, clinician_id: UUID) -> list[UUID]:
        """Get all patient IDs assigned to a clinician."""
        return list(self._assignments.get(clinician_id, set()))

    async def get_assigned_clinician(self, patient_id: UUID) -> UUID | None:
        """Get the clinician assigned to a patient, if any."""
        for clinician_id, patients in self._assignments.items():
            if patient_id in patients:
                return clinician_id
        return None

    def _contacts(self, users: list[User]) -> list[ClinicianContact]:
        """ACTIVE, undeleted clinicians as contacts, primaries first."""
        contacts = [
            ClinicianContact(
                user_id=u.user_id, display_name=u.display_name, email=u.email, phone_e164=u.phone_number,
                role=u.role.value, is_backup=u.user_id in self._backup,
            )
            for u in users
            if u.deleted_at is None and u.status == AccountStatus.ACTIVE and u.role == UserRole.CLINICIAN
        ]
        return sorted(contacts, key=lambda c: c.is_backup)

    async def list_on_call_roster(self) -> list[ClinicianContact]:
        """The on-call roster, primaries first."""
        return self._contacts([u for u in self._users.values() if u.is_on_call])

    async def list_care_team(self, patient_id: UUID) -> list[ClinicianContact]:
        """The clinicians assigned to a patient, primaries first."""
        return self._contacts([
            self._users[clinician_id] for clinician_id, patients in self._assignments.items()
            if patient_id in patients and clinician_id in self._users
        ])

    async def set_on_call_flags(self, user_id: UUID, *, on_call: bool, backup: bool) -> bool:
        """Write both on-call flags; leaving on-call clears the backup flag."""
        async with self._lock:
            user = self._users.get(user_id)
            if user is None or user.deleted_at is not None:
                return False
            user.is_on_call = on_call
            if on_call and backup:
                self._backup.add(user_id)
            else:
                self._backup.discard(user_id)
            return True

    async def set_password_hash(self, user_id: UUID, password_hash: str, *, roles: Collection[UserRole]) -> bool:
        """Write only the password of an ACTIVE, undeleted account with one of ``roles``."""
        async with self._lock:
            if await self.get_by_id(user_id) is None:
                return False
            user = self._users[user_id]  # the stored row: a change made since the read counts
            if user.role not in roles or user.status != AccountStatus.ACTIVE or user.deleted_at is not None:
                return False
            user.password_hash = password_hash
            user.updated_at = datetime.now(timezone.utc)
            return True

    # --- Testing Utilities ---

    async def overwrite(self, user: User) -> User:
        """Store every column of ``user``, to set a state up. Production has no such method (WS-14.F2)."""
        async with self._lock:
            if user.user_id not in self._users:
                raise EntityNotFoundError("User", user.user_id)

            old_user = self._users[user.user_id]

            # Handle email change
            if old_user.email.lower() != user.email.lower():
                del self._users_by_email[old_user.email.lower()]
                self._users_by_email[user.email.lower()] = user.user_id

            self._users[user.user_id] = user

            logger.debug("user_updated", user_id=str(user.user_id))
            return user

    def clear(self) -> None:
        """Clear all data (for testing)."""
        self._users.clear()
        self._users_by_email.clear()
        self._assignments.clear()
        self._backup.clear()

    async def search_users(self, query: str, limit: int = 20) -> list[User]:
        """
        Search users by email or display name.

        Args:
            query: Search query
            limit: Maximum results

        Returns:
            List of matching users
        """
        query_lower = query.lower()
        matches = [
            u
            for u in self._users.values()
            if u.deleted_at is None
            and (query_lower in u.email.lower() or query_lower in u.display_name.lower())
        ]
        return matches[:limit]


class InMemoryUserPreferencesRepository(UserPreferencesRepository):
    """
    In-memory preferences repository for testing.

    NOT suitable for production - data is lost on restart.
    """

    def __init__(self) -> None:
        self._preferences: dict[UUID, UserPreferences] = {}
        self._lock = asyncio.Lock()

    async def save(self, preferences: UserPreferences) -> UserPreferences:
        """Store the first preferences of a user; existing ones stay."""
        async with self._lock:
            stored = self._preferences.setdefault(preferences.user_id, preferences)
            logger.debug("preferences_saved", user_id=str(preferences.user_id))
            return stored

    async def get_by_user_id(self, user_id: UUID) -> UserPreferences | None:
        """Get preferences for a user."""
        return self._preferences.get(user_id)

    async def update(self, user_id: UUID, changes: Mapping[str, Any]) -> UserPreferences:
        """Write the given fields of existing preferences."""
        async with self._lock:
            stored = self._preferences.get(user_id)
            if stored is None:
                raise EntityNotFoundError("UserPreferences", user_id)
            stored.update(**changes)
            logger.debug("preferences_updated", user_id=str(user_id))
            return stored

    async def delete(self, user_id: UUID) -> bool:
        """Delete preferences for a user."""
        async with self._lock:
            if user_id in self._preferences:
                del self._preferences[user_id]
                return True
            return False

    # --- Testing Utilities ---

    def clear(self) -> None:
        """Clear all data (for testing)."""
        self._preferences.clear()

    async def get_users_with_notification_enabled(
        self, channel: str
    ) -> list[UUID]:
        """Get users with specific notification channel enabled."""
        users = []
        for user_id, prefs in self._preferences.items():
            if channel == "email" and prefs.notification_email:
                users.append(user_id)
            elif channel == "sms" and prefs.notification_sms:
                users.append(user_id)
            elif channel == "push" and prefs.notification_push:
                users.append(user_id)
        return users


class InMemoryConsentRepository(ConsentRepository):
    """
    In-memory consent repository for testing.

    NOT suitable for production - data is lost on restart.
    """

    def __init__(self) -> None:
        self._consents: dict[UUID, list[ConsentRecord]] = {}
        self._consents_by_id: dict[UUID, ConsentRecord] = {}
        self._lock = asyncio.Lock()

    async def save(self, consent: ConsentRecord) -> ConsentRecord:
        """Save a consent record under the time it brings, so that a test can choose it. Postgres sets the time."""
        async with self._lock:
            if consent.user_id not in self._consents:
                self._consents[consent.user_id] = []

            self._consents[consent.user_id].append(consent)
            self._consents_by_id[consent.consent_id] = consent

            logger.debug(
                "consent_saved",
                user_id=str(consent.user_id),
                consent_type=consent.consent_type.value,
            )
            return consent

    async def get_by_user_id(self, user_id: UUID) -> list[ConsentRecord]:
        """Get all consent records for a user."""
        records = self._consents.get(user_id, [])
        # Return sorted by timestamp
        return sorted(records, key=lambda c: c.granted_at)

    async def get_by_id(self, consent_id: UUID) -> ConsentRecord | None:
        """Get consent record by ID."""
        return self._consents_by_id.get(consent_id)

    async def has_active_consent(self, user_id: UUID, consent_type: ConsentType) -> bool:
        """Whether the user's latest record of this type grants consent (a tie counts as revoked)."""
        records = [r for r in self._consents.get(user_id, []) if r.consent_type == consent_type]
        if not records:
            return False
        return max(records, key=lambda r: (r.granted_at, not r.granted)).is_active()

    # --- Testing Utilities ---

    def clear(self) -> None:
        """Clear all data (for testing)."""
        self._consents.clear()
        self._consents_by_id.clear()


class InMemoryAccountTokenRepository(AccountTokenRepository):
    """
    In-memory account token repository for testing, on the clock ``now``.

    NOT suitable for production - data is lost on restart.
    """

    def __init__(self, now: Callable[[], datetime] = lambda: datetime.now(timezone.utc)) -> None:
        self._now = now
        self._rows: dict[str, dict[str, Any]] = {}
        self.issued: list[tuple[UUID, str, str]] = []  # user id, purpose, raw token
        self._setup_lock = asyncio.Lock()

    @staticmethod
    def _hash(token: str) -> str:
        return hashlib.sha256(token.encode()).hexdigest()

    async def issue(self, user_id: UUID, purpose: str, ttl: timedelta) -> str:
        """Store the hash of a new token and return the raw token."""
        token, now = secrets.token_urlsafe(32), self._now()
        self._rows[self._hash(token)] = {
            "user_id": user_id, "purpose": purpose, "created_at": now, "expires_at": now + ttl, "used_at": None,
        }
        self.issued.append((user_id, purpose, token))
        return token

    async def consume(self, token: str, purpose: str, *, user_id: UUID | None = None) -> UUID | None:
        """Mark a live token used and return its user id."""
        row, now = self._rows.get(self._hash(token)), self._now()
        if row is None or row["purpose"] != purpose or row["used_at"] is not None or row["expires_at"] <= now:
            return None
        if user_id is not None and row["user_id"] != user_id:
            return None
        row["used_at"] = now
        return row["user_id"]

    async def complete_account_setup(
        self,
        token: str,
        password_hash: str,
        *,
        roles: Collection[UserRole],
        user_repository: InMemoryUserRepository,
    ) -> UUID | None:
        """Use the token up and store the password; a refusal or a failure makes the token usable again."""
        async with self._setup_lock:
            user_id = await self.consume(token, "account_setup")
            if user_id is None:
                return None
            stored = False
            try:
                stored = await user_repository.set_password_hash(user_id, password_hash, roles=roles)
            finally:
                if not stored:
                    self._rows[self._hash(token)]["used_at"] = None
            if not stored:
                logger.warning("account_setup_refused", user_id=str(user_id))
                return None
            return user_id

    async def complete_email_verification(
        self,
        token: str,
        *,
        user_id: UUID | None = None,
        user_repository: InMemoryUserRepository,
    ) -> tuple[UUID, bool] | None:
        """Use the token up and mark the address verified; a refusal or a failure makes the token usable again."""
        async with self._setup_lock:
            owner = await self.consume(token, "email_verification", user_id=user_id)
            if owner is None:
                return None
            stored = False
            try:
                user = await user_repository.get_by_id(owner)
                if user is None:
                    return None
                if user.email_verified:
                    return owner, False
                await user_repository.mark_email_verified(owner)
                stored = True
            except EntityNotFoundError:
                return None
            finally:
                if not stored:
                    self._rows[self._hash(token)]["used_at"] = None
            return owner, True

    async def revoke(self, user_id: UUID, purpose: str) -> int:
        """Mark the user's unused tokens of this purpose used."""
        live = [r for r in self._rows.values()
                if r["user_id"] == user_id and r["purpose"] == purpose and r["used_at"] is None]
        for row in live:
            row["used_at"] = self._now()
        return len(live)

    async def delete_for_user(self, user_id: UUID) -> int:
        """Delete every token row of the user."""
        mine = [h for h, r in self._rows.items() if r["user_id"] == user_id]
        for token_hash in mine:
            del self._rows[token_hash]
        return len(mine)

    # --- Testing Utilities ---

    def rows(self) -> dict[str, dict[str, Any]]:
        """The stored rows by token hash."""
        return dict(self._rows)


class InMemoryErasureRequestRepository(ErasureRequestRepository):
    """
    In-memory erasure request repository for testing.

    NOT suitable for production - data is lost on restart.
    """

    def __init__(self) -> None:
        self.last_conn: object | None = None  # what the last ``publish`` got as its connection
        self.reasons: dict[UUID, str] = {}
        self.local_stores: dict[UUID, dict[str, int]] = {}
        self.now: Callable[[], datetime] = _now
        self._requests: dict[UUID, ErasureStatus] = {}
        self.sent_at: dict[UUID, datetime] = {}  # the last ``user.deleted`` of each request
        self._repeats: dict[UUID, int] = {}
        self._repeat_lock = asyncio.Lock()

    async def finalize(
        self,
        user_id: UUID,
        *,
        request_id: UUID,
        reason: str,
        local_stores: dict[str, int],
        expected_services: Sequence[str],
        publish: Callable[[Any], Awaitable[None]],
        user_repository: InMemoryUserRepository,
        oauth_account_repository: Any = None,
        mfa_repository: Any = None,
    ) -> bool:
        """Anonymise the user, delete the links and the second factor, publish and store the request; a failure undoes what came before."""
        if user_repository._live(user_id) is None:
            return False
        self.last_conn = object()
        async with user_repository.all_or_nothing(user_id, oauth_account_repository, mfa_repository):
            await user_repository.anonymize(user_id, conn=self.last_conn)
            if oauth_account_repository is not None:
                local_stores["oauth_accounts"] = await oauth_account_repository.delete_for_user(
                    user_id, conn=self.last_conn)
            if mfa_repository is not None:
                local_stores["identity_mfa"] = await mfa_repository.delete_for_user(user_id, conn=self.last_conn)
            await publish(self.last_conn)
        now = self.now()
        self.reasons[request_id], self.local_stores[request_id] = reason, dict(local_stores)
        self.sent_at[request_id] = now
        self._requests[request_id] = ErasureStatus(
            request_id=request_id, user_id=user_id, status="fanout" if expected_services else "complete",
            requested_at=now, completed_at=None if expected_services else now,
            services=dict.fromkeys(expected_services))
        return True

    async def record_completion(
        self, request_id: UUID, service_name: str, stores: Mapping[str, int], completed_at: datetime,
    ) -> ErasureStatus | None:
        """Keep the first report of an expected service; the last one completes the request."""
        request = self._requests.get(request_id)
        if request is None or request.services.get(service_name, request) is not None:
            return request  # unknown, unexpected, or reported before
        services = request.services | {service_name: ServiceCompletion(service_name, completed_at, dict(stores))}
        done = all(services.values())
        self._requests[request_id] = replace(
            request, services=services, status="complete" if done else "fanout",
            completed_at=self.now() if done else None)
        return self._requests[request_id]

    async def get_status(self, request_id: UUID) -> ErasureStatus | None:
        """The status of a request."""
        return self._requests.get(request_id)

    async def due_repeats(self, delays: Sequence[timedelta], *, finished_since: datetime) -> list[ErasureRepeat]:
        """The requests whose next repeat is due."""
        due = []
        for request_id, request in self._requests.items():
            count = self._repeats.get(request_id, 0)
            finished_early = request.completed_at is not None and request.completed_at < finished_since
            if (count < len(delays) and self.now() - request.requested_at >= delays[count] and not finished_early
                    and self.now() - self.sent_at[request_id] >= delays[0]):
                due.append(ErasureRepeat(request_id, request.user_id, self.reasons[request_id], count))
        return due

    async def unconfirmed(self, age: timedelta) -> list[UUID]:
        """The open requests older than ``age``."""
        return [request_id for request_id, request in self._requests.items()
                if request.status == "fanout" and self.now() - request.requested_at >= age]

    async def record_repeat(
        self, repeat: ErasureRepeat, *, gap: timedelta, publish: Callable[[Any], Awaitable[None]],
    ) -> bool:
        """Count the repeat, but only once ``publish`` has succeeded."""
        async with self._repeat_lock:
            if (self._repeats.get(repeat.request_id, 0) != repeat.repeat_count
                    or self.now() - self.sent_at[repeat.request_id] < gap):
                return False
            self.last_conn = object()
            await publish(self.last_conn)
            self._repeats[repeat.request_id] = repeat.repeat_count + 1
            self.sent_at[repeat.request_id] = self.now()
            return True
