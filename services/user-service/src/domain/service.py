"""
Solace-AI User Service - Domain Service.

Business logic for user management, authentication workflows, and preferences.
Implements the service layer pattern for coordinating domain operations.

Architecture Layer: Domain
Principles: Single Responsibility, Dependency Inversion, Domain Events
"""
from __future__ import annotations

import asyncio
import ipaddress
import secrets
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import TYPE_CHECKING, Any
from urllib.parse import urlencode, urlsplit
from uuid import UUID

import httpx
import structlog
from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

from solace_common.request_context import acting_as_user
from solace_infrastructure.runtime import is_strict_environment
from solace_security.phi_codec import PHIConfigError, PHIDecryptError

from .entities import User, UserPreferences
from .value_objects import AccountStatus, CareTeam, ClinicianContact, ConsentRecord, ConsentType, UserRole

try:
    from solace_security.service_auth import ServiceTokenManager, ServiceIdentity, service_auth_headers
    _SERVICE_AUTH_AVAILABLE = True
except ImportError:
    _SERVICE_AUTH_AVAILABLE = False

if TYPE_CHECKING:
    from solace_infrastructure.gdpr.erasure import UserDataErasure

    from ..infrastructure.repository import (
        AccountTokenRepository,
        ConsentRepository,
        UserPreferencesRepository,
        UserRepository,
    )
    from ..infrastructure.password_service import PasswordService
    from ..events import EventPublisher

logger = structlog.get_logger(__name__)

# The only texts a failed operation returns (MVP-327). Exception text can carry connection details, the
# rejected input or the email address, so results get one of these and logs get the exception's type.
REGISTRATION_FAILED = "Registration failed"
PROFILE_UPDATE_FAILED = "Profile update failed"
ACCOUNT_DELETION_FAILED = "Account deletion failed"
PASSWORD_CHANGE_FAILED = "Password change failed"  # noqa: S105 - a message, not a secret
EMAIL_VERIFICATION_FAILED = "Email verification failed"
VERIFICATION_EMAIL_FAILED = "Verification email could not be sent"
PROVISIONING_FAILED = "The account could not be created"
ACCOUNT_SETUP_FAILED = "Account setup failed"
PREFERENCES_UPDATE_FAILED = "Preferences update failed"
CONSENT_RECORD_FAILED = "Consent could not be recorded"
ON_CALL_UPDATE_FAILED = "On-call update failed"
CLINICIAN_NOT_ACTIVE = "The clinician's account is not active"

# The roles only an operator can create (D-13), and how long their one-time set-password link works.
PRIVILEGED_ROLES = frozenset({UserRole.CLINICIAN, UserRole.ADMIN})
ACCOUNT_SETUP_TTL = timedelta(hours=72)

# The crisis pager gives up on a care-team lookup after 3 s. A consent read that stalls gets this share of it,
# so the clinicians, already read by then, still arrive.
CONSENT_READ_TIMEOUT_SECONDS = 1.0


def _is_reachable_host(url: str) -> bool:
    """Whether ``url`` names a host that a link opened on someone else's device could reach."""
    try:
        host = (urlsplit(url).hostname or "").rstrip(".")
    except ValueError:
        return False
    if not host or host == "localhost" or host.endswith(".localhost"):
        return False
    try:
        address = ipaddress.ip_address(host)
    except ValueError:
        return True  # a DNS name
    return not (address.is_loopback or address.is_unspecified)


def _is_encrypted_or_unroutable(url: str) -> bool:
    """Whether a link on ``url`` keeps its one-time token off the network in clear text.

    True for https, and for http on a ``.invalid`` host: that name never resolves (RFC 2606), and the strict
    end-to-end profile links to one.
    """
    parts = urlsplit(url)
    host = (parts.hostname or "").rstrip(".")
    return parts.scheme == "https" or (parts.scheme == "http" and host.endswith(".invalid"))


class ServiceIntegrationSettings(BaseSettings):
    """Configuration for inter-service communication."""

    therapy_service_url: str = Field(
        default="http://localhost:8004",
        description="URL of the Therapy Service for progress data",
    )
    notification_service_url: str = Field(
        default="http://notification-service:8003",
        validation_alias="SERVICE_NOTIFICATION_SERVICE_URL",
        description="URL of the Notification Service for emails/SMS",
    )
    frontend_url: str = Field(
        default="http://localhost:3000",
        description="Frontend URL for verification links",
    )
    request_timeout: float = Field(
        default=10.0,
        ge=1.0,
        le=60.0,
        description="HTTP request timeout in seconds",
    )

    model_config = SettingsConfigDict(
        env_prefix="USER_SERVICE_",
        env_file=".env",
        extra="ignore",
        populate_by_name=True,
    )

    def validate_for_environment(self, environment: str) -> None:
        """
        Refuse a link base that nobody outside this host can open, or that is not https, in a strict environment.

        Strict is ``environment`` or the bare ``ENVIRONMENT`` being staging or production (D-14).

        Raises:
            ValueError: naming ``USER_SERVICE_FRONTEND_URL``, never its value.
        """
        if not (is_strict_environment(environment) or is_strict_environment()):
            return
        if not _is_reachable_host(self.frontend_url):
            raise ValueError(
                "USER_SERVICE_FRONTEND_URL must be an absolute URL whose host is not localhost or a loopback address"
            )
        if not _is_encrypted_or_unroutable(self.frontend_url):
            raise ValueError("USER_SERVICE_FRONTEND_URL must be an https URL")


# --- Result Types ---


@dataclass
class CreateUserResult:
    """Result of user creation operation."""
    success: bool = False
    user: User | None = None
    error: str | None = None
    error_code: str | None = None


@dataclass
class ProvisionResult:
    """Result of creating a privileged account.

    On failure ``user_id`` is set only when an account may have been left behind.
    """
    success: bool = False
    user_id: UUID | None = None
    setup_token: str | None = field(default=None, repr=False)
    error: str | None = None
    error_code: str | None = None


class ProvisioningCancelled(asyncio.CancelledError):
    """Provisioning was cancelled. ``user_id`` is set only when an account may have been left behind."""

    def __init__(self, user_id: UUID | None) -> None:
        super().__init__()
        self.user_id = user_id


@dataclass
class UpdateUserResult:
    """Result of user update operation."""
    success: bool = False
    user: User | None = None
    error: str | None = None
    error_code: str | None = None


@dataclass
class DeleteUserResult:
    """Result of user deletion operation."""
    success: bool = False
    error: str | None = None
    error_code: str | None = None


@dataclass
class PasswordChangeResult:
    """Result of password change operation."""
    success: bool = False
    error: str | None = None
    error_code: str | None = None


@dataclass
class EmailVerificationResult:
    """Result of email verification operation."""
    success: bool = False
    error: str | None = None
    error_code: str | None = None


@dataclass
class UpdatePreferencesResult:
    """Result of preferences update operation."""
    success: bool = False
    preferences: UserPreferences | None = None
    error: str | None = None
    error_code: str | None = None


@dataclass
class ConsentResult:
    """Result of consent recording operation."""
    success: bool = False
    consent: ConsentRecord | None = None
    error: str | None = None
    error_code: str | None = None


@dataclass
class UserProgress:
    """User progress summary."""
    user_id: UUID
    total_sessions: int = 0
    completed_assessments: int = 0
    streak_days: int = 0
    total_minutes: int = 0
    last_session: datetime | None = None
    mood_trend: str = "stable"
    engagement_score: float = 0.0


# --- Domain Service ---


class UserService:
    """
    User domain service coordinating user management operations.

    Responsibilities:
    - User CRUD operations with business rule validation
    - Password management and verification
    - Email verification workflow
    - Preferences management
    - Consent tracking for compliance
    - Domain event publishing

    Design Patterns:
    - Service Layer: Coordinates operations across repositories
    - Result Pattern: Returns structured results for error handling
    - Domain Events: Publishes events for async processing
    """

    def __init__(
        self,
        user_repository: UserRepository,
        preferences_repository: UserPreferencesRepository,
        consent_repository: ConsentRepository | None = None,
        password_service: PasswordService | None = None,
        event_publisher: EventPublisher | None = None,
        integration_settings: ServiceIntegrationSettings | None = None,
        max_login_attempts: int = 5,
        lockout_duration_minutes: int = 30,
        verification_token_expiry_hours: int = 24,
        account_token_repository: AccountTokenRepository | None = None,
        http_client_factory: Callable[[], httpx.AsyncClient] | None = None,
    ) -> None:
        """
        Initialize user service.

        Args:
            user_repository: Repository for user persistence
            preferences_repository: Repository for preferences persistence
            consent_repository: Optional repository for consent records
            password_service: Service for password hashing/verification
            event_publisher: Optional publisher for domain events
            integration_settings: Settings for inter-service communication
            max_login_attempts: Max failed login attempts before lockout
            lockout_duration_minutes: Duration of account lockout
            verification_token_expiry_hours: Email verification token expiry
            account_token_repository: One-time tokens; without it no verification link can be issued
            http_client_factory: Builds the client that sends verification emails
        """
        self._user_repo = user_repository
        self._prefs_repo = preferences_repository
        self._consent_repo = consent_repository
        self._password_service = password_service
        self._event_publisher = event_publisher
        self._integration_settings = integration_settings or ServiceIntegrationSettings()
        self._max_login_attempts = max_login_attempts
        self._lockout_duration_minutes = lockout_duration_minutes
        self._verification_token_expiry_hours = verification_token_expiry_hours
        self._account_tokens = account_token_repository
        self._http_client_factory = http_client_factory

        # GDPR right-to-erasure orchestrator (REV-17), built lazily on first use.
        self._user_data_erasure: UserDataErasure | None = None

        # Service auth for inter-service calls
        self._token_manager: ServiceTokenManager | None = None
        if _SERVICE_AUTH_AVAILABLE:
            try:
                self._token_manager = ServiceTokenManager()
            except Exception:
                logger.warning("service_token_manager_init_failed", hint="inter-service calls will be unauthenticated")

        # Statistics tracking
        self._stats = {
            "users_created": 0,
            "users_updated": 0,
            "users_deleted": 0,
            "password_changes": 0,
            "email_verifications": 0,
        }

    def _get_service_auth_headers(self, target_service: str) -> dict[str, str]:
        """Get auth headers for inter-service HTTP calls."""
        if self._token_manager is None:
            return {}
        try:
            creds = self._token_manager.get_or_create_token(
                ServiceIdentity.USER.value, target_service,
            )
            return {
                "Authorization": f"Bearer {creds.token}",
                "X-Service-Name": ServiceIdentity.USER.value,
            }
        except Exception:
            logger.warning("service_auth_header_failed", target=target_service)
            return {}

    # --- User CRUD Operations ---

    async def create_user(
        self,
        email: str,
        password_hash: str,
        display_name: str,
        timezone: str = "UTC",
        locale: str = "en-US",
        role: UserRole = UserRole.USER,
        *,
        send_verification_email: bool = True,
    ) -> CreateUserResult:
        """
        Create a new user account.

        Business Rules:
        - Email must be unique; the insert alone decides it, so that a store which only reads, or cannot decrypt the
          stored row, gives a known address the same result as a new one (MVP-217)
        - The user and the default preferences are saved together or not at all (MVP-106)
        - Password must already be hashed by caller
        - Initial status is PENDING_VERIFICATION
        - A one-time verification token is issued and emailed once the account is saved
        - A value that no account may hold is CREATE_FAILED, whether or not the address is known (MVP-217)

        Args:
            email: User email (will be normalized)
            password_hash: Pre-hashed password
            display_name: User display name
            timezone: User timezone (IANA format)
            locale: User locale (ll or ll-CC)
            role: Initial user role
            send_verification_email: False if the caller sends it itself, with ``send_verification_email``

        Returns:
            CreateUserResult with user or error
        """
        # Imported here: infrastructure.repository imports this package.
        from ..infrastructure.repository import DuplicateEntityError

        try:
            # Create user entity. Before the insert: an invalid value must fail alike for a known address.
            user = User(
                email=email.lower().strip(),
                password_hash=password_hash,
                display_name=display_name.strip(),
                timezone=timezone,
                locale=locale,
                role=role,
                status=AccountStatus.PENDING_VERIFICATION,
            )

            # Persist the user with default preferences, in one transaction. Registration has no
            # authenticated request, and user_preferences is under per-user RLS, so both rows are
            # written as the new user (MVP-034, MVP-106).
            with acting_as_user(user.user_id):
                saved_user = await self._user_repo.save_with_preferences(
                    user,
                    UserPreferences(user_id=user.user_id),
                    preferences_repository=self._prefs_repo,
                )

            # Update statistics
            self._stats["users_created"] += 1

            # Publish domain event. The account is committed by now, so an event failure is logged and
            # not returned: CREATE_FAILED must always mean that no account exists.
            if self._event_publisher:
                try:
                    await self._event_publisher.publish_user_created(saved_user)
                except Exception as e:
                    logger.error(
                        "user_created_event_failed",
                        user_id=str(saved_user.user_id),
                        error_type=type(e).__name__,
                    )

            logger.info("user_created", user_id=str(saved_user.user_id))

            if send_verification_email:
                await self.send_verification_email(saved_user)

            return CreateUserResult(success=True, user=saved_user)

        except DuplicateEntityError:
            # The unique index refused the address: it is known, or a signup at the same moment took it.
            return CreateUserResult(
                error="Email already registered",
                error_code="EMAIL_EXISTS",
            )
        except Exception as e:
            logger.error("user_creation_failed", error_type=type(e).__name__)
            return CreateUserResult(
                error=REGISTRATION_FAILED,
                error_code="CREATE_FAILED",
            )

    async def provision_privileged_account(
        self,
        *,
        email: str,
        display_name: str,
        phone_e164: str,
        role: UserRole,
        on_call: bool = False,
        backup: bool = False,
    ) -> ProvisionResult:
        """
        Create a clinician or admin account and its one-time set-password token.

        Only the operator CLI calls this (``scripts.provision_clinician``); no route may (D-13).

        Business Rules:
        - Only CLINICIAN and ADMIN; the on-call and backup flags are for clinicians only
        - The account starts ACTIVE and verified, with a random password nobody knows
        - The clinician goes on call last, once the setup token exists
        - A failure or one cancellation removes the new account again, so the command can be rerun with the same email

        Args:
            email: Account email (will be normalized)
            display_name: Display name
            phone_e164: Phone number, already validated as E.164
            role: CLINICIAN or ADMIN
            on_call: Put the clinician on call
            backup: Page them after the primaries (has no effect off call)

        Returns:
            ProvisionResult with the user ID and the raw setup token, or an error

        Raises:
            ProvisioningCancelled: the task was cancelled; removing the new account was tried first
            asyncio.CancelledError: cancelled again during that removal; the account may still exist
        """
        # Imported here: infrastructure.repository imports this package.
        from ..infrastructure.repository import DuplicateEntityError

        if role not in PRIVILEGED_ROLES or ((on_call or backup) and role != UserRole.CLINICIAN):
            return ProvisionResult(error=PROVISIONING_FAILED, error_code="INVALID_ROLE")
        if self._password_service is None or self._account_tokens is None:
            return ProvisionResult(error=PROVISIONING_FAILED, error_code="SERVICE_UNAVAILABLE")

        new_id: UUID | None = None
        try:
            if await self._user_repo.get_by_email(email.lower().strip()):
                return ProvisionResult(error="Email already registered", error_code="EMAIL_EXISTS")

            user = User(
                email=email.lower().strip(),
                password_hash=self._password_service.hash_password(secrets.token_urlsafe(32)),
                display_name=display_name.strip(),
                role=role,
                status=AccountStatus.ACTIVE,
                email_verified=True,
                phone_number=phone_e164,
            )
            new_id = user.user_id  # set before the insert: a lost reply can follow a commit
            with acting_as_user(new_id):
                await self._user_repo.save_with_preferences(
                    user,
                    UserPreferences(user_id=user.user_id),
                    preferences_repository=self._prefs_repo,
                )
            token = await self._account_tokens.issue(new_id, "account_setup", ACCOUNT_SETUP_TTL)
            if on_call and not await self._user_repo.set_on_call_flags(new_id, on_call=True, backup=backup):
                raise RuntimeError("the new account was not found")

            self._stats["users_created"] += 1
            logger.info(
                "privileged_account_provisioned",
                user_id=str(new_id),
                role=role.value,
                on_call=on_call,
                backup=on_call and backup,
            )
            return ProvisionResult(success=True, user_id=new_id, setup_token=token)

        except DuplicateEntityError:
            return ProvisionResult(error="Email already registered", error_code="EMAIL_EXISTS")
        except asyncio.CancelledError:
            logger.warning("privileged_account_provisioning_cancelled")
            # Not protected: a second Ctrl-C abandons the removal and can leave the account (see the runbook).
            left = await self._remove_unfinished_account(new_id)
            raise ProvisioningCancelled(left) from None
        except Exception as e:
            logger.error("privileged_account_provisioning_failed", error_type=type(e).__name__)
            left = await self._remove_unfinished_account(new_id)
            return ProvisionResult(user_id=left, error=PROVISIONING_FAILED, error_code="PROVISION_FAILED")

    async def _remove_unfinished_account(self, user_id: UUID | None) -> UUID | None:
        """Delete an account whose provisioning did not finish, if there is one; its ID if it could not be deleted."""
        if user_id is None:
            return None
        try:
            await self._user_repo.delete(user_id)
            return None
        except Exception as e:
            logger.error("unfinished_account_not_removed", user_id=str(user_id), error_type=type(e).__name__)
            return user_id

    async def get_user(self, user_id: UUID) -> User | None:
        """
        Get user by ID.

        Args:
            user_id: User identifier

        Returns:
            User entity or None if not found
        """
        return await self._user_repo.get_by_id(user_id)

    async def get_user_by_email(self, email: str) -> User | None:
        """
        Get user by email address.

        Args:
            email: User email (will be normalized)

        Returns:
            User entity or None if not found
        """
        return await self._user_repo.get_by_email(email.lower().strip())

    async def update_user(
        self,
        user_id: UUID,
        **updates: Any,
    ) -> UpdateUserResult:
        """
        Update user profile fields.

        Business Rules:
        - Only allowed fields can be updated
        - Immutable fields (user_id, email, created_at) rejected
        - Status changes must follow state machine rules

        Args:
            user_id: User identifier
            **updates: Field updates (display_name, timezone, locale, etc.)

        Returns:
            UpdateUserResult with updated user or error
        """
        # Imported here: infrastructure.repository imports this package.
        from ..infrastructure.repository import EntityNotFoundError

        try:
            user = await self._user_repo.get_by_id(user_id)
            if not user:
                return UpdateUserResult(
                    error="User not found",
                    error_code="USER_NOT_FOUND",
                )

            # Filter to allowed fields
            allowed_fields = {"display_name", "timezone", "locale", "avatar_url", "bio"}
            filtered_updates = {
                k: v for k, v in updates.items()
                if k in allowed_fields and v is not None
            }

            if not filtered_updates:
                return UpdateUserResult(success=True, user=user)

            # Validate the updates using entity method, and store them as the entity normalizes them
            user.update_profile(**filtered_updates)
            filtered_updates = {k: getattr(user, k) for k in filtered_updates}

            # Persist only these fields
            updated_user = await self._user_repo.update_profile(user_id, **filtered_updates)

            # Update statistics
            self._stats["users_updated"] += 1

            logger.info(
                "user_updated",
                user_id=str(user_id),
                fields=list(filtered_updates.keys()),
            )

            return UpdateUserResult(success=True, user=updated_user)

        except EntityNotFoundError:
            # Deleted since the read above.
            return UpdateUserResult(error="User not found", error_code="USER_NOT_FOUND")
        except ValueError as e:
            # A ValueError's text quotes the rejected value (pydantic), so it is not passed on.
            logger.warning("user_update_rejected", user_id=str(user_id), error_type=type(e).__name__)
            return UpdateUserResult(error=PROFILE_UPDATE_FAILED, error_code="VALIDATION_ERROR")
        except Exception as e:
            logger.error("user_update_failed", user_id=str(user_id), error_type=type(e).__name__)
            return UpdateUserResult(
                error=PROFILE_UPDATE_FAILED,
                error_code="UPDATE_FAILED",
            )

    def _get_user_data_erasure(self) -> "UserDataErasure":
        """Lazily build the service's GDPR right-to-erasure orchestrator (REV-17).

        The orchestrator registers this service's PHI stores (``user_profile``
        soft-delete/anonymize + ``user_preferences`` hard delete) once and is
        reused across calls; each :meth:`UserDataErasure.erase` run is stateless.
        """
        if self._user_data_erasure is None:
            from .erasure import build_user_data_erasure

            self._user_data_erasure = build_user_data_erasure(
                self._user_repo,
                self._prefs_repo,
            )
        return self._user_data_erasure

    async def delete_user(
        self,
        user_id: UUID,
        reason: str | None = None,
    ) -> DeleteUserResult:
        """
        Erase a user account under the GDPR right-to-erasure contract (REV-17).

        Business Rules:
        - Drives ALL of the user's PHI stores through the shared
          ``UserDataErasure`` orchestrator (fail-loud: a partial erasure is
          NEVER reported as success).
        - The users row is soft-deleted/anonymized (RETAINED for FK integrity +
          legal/audit retention); ``user_preferences`` is hard-deleted.
        - All sessions should be revoked by caller.

        Args:
            user_id: User identifier
            reason: Optional deletion reason for audit

        Returns:
            DeleteUserResult indicating success or error
        """
        try:
            # Preserve the existing 404/not-found contract before erasing.
            user = await self._user_repo.get_by_id(user_id)
            if not user:
                return DeleteUserResult(
                    error="User not found",
                    error_code="USER_NOT_FOUND",
                )

            def _audit_emit(report: Any) -> None:
                logger.info(
                    "gdpr_erasure_audit",
                    user_id=str(user_id),
                    reason=reason,
                    stores=report.deleted,
                    total_deleted=report.total_deleted,
                )

            # Drive every registered PHI store. On partial failure the shared
            # contract raises ErasureIncomplete (caught below) so we never
            # report a partial erasure as a successful deletion.
            erasure = self._get_user_data_erasure()
            await erasure.erase(str(user_id), audit_emit=_audit_emit)

            # Update statistics
            self._stats["users_deleted"] += 1

            # Publish domain event
            if self._event_publisher:
                await self._event_publisher.publish_user_deleted(user_id, reason)

            logger.info(
                "user_deleted",
                user_id=str(user_id),
                reason=reason,
            )

            return DeleteUserResult(success=True)

        except Exception as e:
            logger.error("user_deletion_failed", user_id=str(user_id), error_type=type(e).__name__)
            return DeleteUserResult(
                error=ACCOUNT_DELETION_FAILED,
                error_code="DELETE_FAILED",
            )

    # --- Password Management ---

    async def change_password(
        self,
        user_id: UUID,
        current_password: str,
        new_password_hash: str,
    ) -> PasswordChangeResult:
        """
        Change user password.

        Business Rules:
        - Current password must be verified
        - New password must already be hashed
        - Refused for a suspended or inactive account, and when the password was changed since it was verified
        - All sessions should be revoked by caller

        Args:
            user_id: User identifier
            current_password: Current password (plaintext)
            new_password_hash: New password (pre-hashed)

        Returns:
            PasswordChangeResult indicating success or error
        """
        try:
            user = await self._user_repo.get_by_id(user_id)
            if not user:
                return PasswordChangeResult(
                    error="User not found",
                    error_code="USER_NOT_FOUND",
                )

            # Verify current password
            if self._password_service:
                result = await self._password_service.verify_password_async(
                    current_password,
                    user.password_hash,
                )
                if not result.is_valid:
                    return PasswordChangeResult(
                        error="Current password is incorrect",
                        error_code="INVALID_PASSWORD",
                    )
            else:
                # Fallback: simple comparison (not recommended for production)
                return PasswordChangeResult(
                    error="Password service not configured",
                    error_code="SERVICE_UNAVAILABLE",
                )

            # Persist the password, unless the account or its password changed since the read
            if not await self._user_repo.replace_password_hash(
                user_id, old_hash=user.password_hash, new_hash=new_password_hash,
            ):
                if await self._user_repo.get_by_id(user_id) is None:
                    return PasswordChangeResult(error="User not found", error_code="USER_NOT_FOUND")
                logger.warning("password_change_refused", user_id=str(user_id))
                return PasswordChangeResult(error=PASSWORD_CHANGE_FAILED, error_code="CHANGE_FAILED")

            # Update statistics
            self._stats["password_changes"] += 1

            logger.info("password_changed", user_id=str(user_id))

            return PasswordChangeResult(success=True)

        except Exception as e:
            logger.error("password_change_failed", user_id=str(user_id), error_type=type(e).__name__)
            return PasswordChangeResult(
                error=PASSWORD_CHANGE_FAILED,
                error_code="CHANGE_FAILED",
            )

    async def complete_account_setup(self, token: str, new_password_hash: str) -> PasswordChangeResult:
        """
        Set the first password of a provisioned account with its one-time link.

        Business Rules:
        - The token works once, for 72 hours, and only for an ACTIVE clinician or admin
        - The token is used up only if the password is stored: after a failure or a refusal it still works
        - Every other case is INVALID_TOKEN: the caller cannot tell which
        - The caller checks the password policy first, so a weak password does not use the token up

        Args:
            token: The raw token of the set-password link
            new_password_hash: New password (pre-hashed)

        Returns:
            PasswordChangeResult indicating success or error
        """
        invalid_token = PasswordChangeResult(error="Invalid account setup token", error_code="INVALID_TOKEN")
        try:
            if self._account_tokens is None:
                logger.warning("account_setup_tokens_unavailable")
                return invalid_token
            user_id = await self._account_tokens.complete_account_setup(
                token, new_password_hash, roles=PRIVILEGED_ROLES, user_repository=self._user_repo,
            )
            if user_id is None:
                return invalid_token

            self._stats["password_changes"] += 1
            logger.info("account_setup_completed", user_id=str(user_id))
            return PasswordChangeResult(success=True)

        except Exception as e:
            logger.error("account_setup_failed", error_type=type(e).__name__)
            return PasswordChangeResult(error=ACCOUNT_SETUP_FAILED, error_code="CHANGE_FAILED")

    # --- Email Verification ---

    async def verify_email(
        self,
        user_id: UUID | None,
        token: str,
    ) -> EmailVerificationResult:
        """
        Verify user email address.

        Business Rules:
        - The token works once, until it expires, and only for its own user (MVP-230)
        - The token is used up only if the address is verified: after a failure it still works
        - An unknown user, or a token that is unknown, used, expired or another user's, is always
          INVALID_TOKEN: the caller cannot tell which
        - PENDING_VERIFICATION becomes ACTIVE; a suspended or inactive account keeps its status

        Args:
            user_id: User identifier, or None when only the token is known
            token: Verification token

        Returns:
            EmailVerificationResult indicating success or error
        """
        invalid_token = EmailVerificationResult(error="Invalid verification token", error_code="INVALID_TOKEN")
        already_verified = EmailVerificationResult(error="Email already verified", error_code="ALREADY_VERIFIED")
        try:
            if user_id is not None:
                # Checked first, so that neither case uses the token up.
                user = await self._user_repo.get_by_id(user_id)
                if not user:
                    return invalid_token
                if user.email_verified:
                    return already_verified

            if self._account_tokens is None:
                logger.warning("verification_tokens_unavailable")
                return invalid_token
            completed = await self._account_tokens.complete_email_verification(
                token, user_id=user_id, user_repository=self._user_repo,
            )
            if completed is None:
                return invalid_token
            user_id, newly_verified = completed
            if not newly_verified:
                return already_verified

            # Update statistics
            self._stats["email_verifications"] += 1

            # Publish domain event
            if self._event_publisher:
                await self._event_publisher.publish_email_verified(user_id)

            logger.info("email_verified", user_id=str(user_id))

            return EmailVerificationResult(success=True)

        except Exception as e:
            logger.error("email_verification_failed", user_id=str(user_id), error_type=type(e).__name__)
            return EmailVerificationResult(
                error=EMAIL_VERIFICATION_FAILED,
                error_code="VERIFICATION_FAILED",
            )

    async def send_verification_email(self, user: User) -> bool:
        """Email a new account its first verification link, and report whether the email was accepted.

        Never raises. A token store failure is logged: the account exists and the user can ask for a new link.
        """
        email_sent = False
        try:
            _, email_sent = await self._issue_verification_email(user)
        except Exception as e:
            logger.error(
                "verification_token_issue_failed",
                user_id=str(user.user_id),
                error_type=type(e).__name__,
            )

        if not email_sent:
            logger.warning(
                "initial_verification_email_failed",
                user_id=str(user.user_id),
            )
        return email_sent

    async def resend_verification_email(
        self,
        user_id: UUID,
    ) -> tuple[str | None, str | None]:
        """
        Revoke the user's previous verification links and email a new one.

        Args:
            user_id: User identifier

        Returns:
            Tuple of (new_token, error_message)
        """
        try:
            user = await self._user_repo.get_by_id(user_id)
            if not user:
                return None, "User not found"

            if user.email_verified:
                return None, "Email already verified"

            if self._account_tokens is not None:
                await self._account_tokens.revoke(user_id, "email_verification")
            new_token, email_sent = await self._issue_verification_email(user)
            if new_token is None:
                return None, VERIFICATION_EMAIL_FAILED

            logger.info("verification_token_regenerated", user_id=str(user_id))

            if not email_sent:
                logger.warning(
                    "verification_email_send_failed",
                    user_id=str(user_id),
                )
                # Token is saved, email failed - user can retry or use token directly

            return new_token, None

        except Exception as e:
            logger.error("verification_resend_failed", user_id=str(user_id), error_type=type(e).__name__)
            return None, VERIFICATION_EMAIL_FAILED

    async def resend_verification_email_by_email(self, email: str) -> None:
        """Resend a verification email by ADDRESS, enumeration-safe (REV-31).

        Breaks the production deadlock where an unverified user whose initial
        verification email failed to send cannot log in (prod blocks unverified
        login) and therefore cannot reach the authenticated resend path. Looks the
        user up by email and, only if they exist AND are not already verified,
        regenerates the token and re-sends. Logs nothing that distinguishes
        "unknown email" from "already verified", so the endpoint can always answer
        204 without leaking which addresses are registered. Never raises — the
        underlying per-user resend collects its own errors.
        """
        user = await self._user_repo.get_by_email(email.lower())
        if user is None:
            logger.info("resend_verification_unknown_email")  # no enumeration signal
            return
        if user.email_verified:
            logger.info("resend_verification_already_verified", user_id=str(user.user_id))
            return
        # Delegate to the per-user regenerate+send; ignore its (token, error) tuple.
        await self.resend_verification_email(user.user_id)

    async def _issue_verification_email(self, user: User) -> tuple[str | None, bool]:
        """Issue a verification token and email its link: the raw token and whether the email was accepted.

        Without a token repository nothing is issued or sent. A token store error propagates.
        """
        if self._account_tokens is None:
            logger.warning("verification_tokens_unavailable")
            return None, False
        token = await self._account_tokens.issue(
            user.user_id, "email_verification", timedelta(hours=self._verification_token_expiry_hours)
        )
        sent = await self._send_verification_email(
            email=user.email, display_name=user.display_name, token=token, user_id=user.user_id
        )
        return token, sent

    async def _send_verification_email(
        self,
        email: str,
        display_name: str,
        token: str,
        *,
        user_id: UUID,
    ) -> bool:
        """
        Send verification email via notification service.

        Args:
            email: Recipient email address
            display_name: User's display name
            token: Verification token
            user_id: User the token belongs to

        Returns:
            True if the notification service accepted the email, False otherwise
        """
        query = urlencode({"user_id": str(user_id), "token": token})
        verification_link = f"{self._integration_settings.frontend_url.rstrip('/')}/verify-email?{query}"

        return await self._send_account_email(email, "email_verification", {
            "display_name": display_name,
            "verification_link": verification_link,
            "expiry_hours": self._verification_token_expiry_hours,
        }, log_name="verification_email")

    async def send_account_exists_email(self, user: User) -> bool:
        """
        Tell the owner of an account that somebody tried to register their address again (MVP-217).

        Nothing the caller of register typed goes into the mail: they need not be the owner.

        Args:
            user: The stored account

        Returns:
            True if the notification service accepted the email, False otherwise
        """
        return await self._send_account_email(user.email, "account_exists", {
            "display_name": user.display_name,
            "login_link": f"{self._integration_settings.frontend_url.rstrip('/')}/login",
        }, log_name="account_exists_email")

    async def _send_account_email(
        self, email: str, template_type: str, variables: dict[str, Any], *, log_name: str,
    ) -> bool:
        """Post one email to the notification service: whether it was accepted. Never raises.

        ``log_name`` starts the log events that are not about the notification service as such.
        """
        url = f"{self._integration_settings.notification_service_url}/api/v1/notifications/email"
        timeout = httpx.Timeout(self._integration_settings.request_timeout)

        payload = {
            "to_email": email,
            "template_type": template_type,
            "variables": variables,
            "priority": "high",
        }

        try:
            headers = await service_auth_headers("notification-service")
            client_factory = self._http_client_factory or (lambda: httpx.AsyncClient(timeout=timeout))
            async with client_factory() as client:
                response = await client.post(url, json=payload, headers=headers)
                response.raise_for_status()

                logger.info(f"{log_name}_sent", template=template_type)
                return True

        except httpx.TimeoutException:
            logger.warning("notification_service_timeout", url=url)
            return False
        except httpx.HTTPStatusError as e:
            logger.warning(
                "notification_service_http_error",
                status_code=e.response.status_code,
            )
            return False
        except Exception as e:
            logger.error(f"{log_name}_send_error", error_type=type(e).__name__)
            return False

    # --- Login Tracking ---

    async def record_login_attempt(
        self,
        user_id: UUID,
        success: bool,
    ) -> bool:
        """
        Record login attempt for security tracking.

        Args:
            user_id: User identifier
            success: Whether login was successful

        Returns:
            False when a successful login must be refused after all: the account was locked, suspended or deleted
            since the caller checked it, or the store failed and cannot rule that out. A client can cause that
            failure with parallel logins, so it must not let the login through. Always True for a failed login.
        """
        try:
            if success:
                recorded = await self._user_repo.record_login_success(user_id)
                if recorded:
                    logger.info("login_successful", user_id=str(user_id))
                else:
                    logger.warning("login_refused_account_changed", user_id=str(user_id))
                return recorded

            attempts = await self._user_repo.record_login_failure(
                user_id,
                max_attempts=self._max_login_attempts,
                lockout=timedelta(minutes=self._lockout_duration_minutes),
            )
            if attempts is not None:
                locked = attempts >= self._max_login_attempts
                logger.warning("account_locked" if locked else "login_failed", user_id=str(user_id), attempts=attempts)

        except Exception as e:
            logger.error(
                "login_attempt_record_failed",
                user_id=str(user_id),
                error_type=type(e).__name__,
            )
            return not success
        return True

    # --- Preferences Management ---

    async def get_preferences(self, user_id: UUID) -> UserPreferences | None:
        """
        Get user preferences.

        Args:
            user_id: User identifier

        Returns:
            UserPreferences or None if not found
        """
        return await self._prefs_repo.get_by_user_id(user_id)

    async def update_preferences(
        self,
        user_id: UUID,
        **updates: Any,
    ) -> UpdatePreferencesResult:
        """
        Update user preferences.

        Args:
            user_id: User identifier
            **updates: Preference field updates

        Returns:
            UpdatePreferencesResult with updated preferences or error
        """
        try:
            # Every step runs as the preferences' owner (per-user RLS, MVP-034). Read as anyone else, an
            # existing row is hidden, and the default create below would reset the user's stored choices.
            with acting_as_user(user_id):
                preferences = await self._prefs_repo.get_by_user_id(user_id)
                if not preferences:
                    # Create default preferences if not exists
                    preferences = UserPreferences(user_id=user_id)
                    await self._prefs_repo.save(preferences)

                # Apply updates
                filtered_updates = {k: v for k, v in updates.items() if v is not None}
                if filtered_updates:
                    preferences.update(**filtered_updates)

                # Persist changes
                updated_prefs = await self._prefs_repo.update(preferences)

            logger.info(
                "preferences_updated",
                user_id=str(user_id),
                fields=list(filtered_updates.keys()),
            )

            return UpdatePreferencesResult(success=True, preferences=updated_prefs)

        except ValueError as e:
            logger.warning("preferences_update_rejected", user_id=str(user_id), error_type=type(e).__name__)
            return UpdatePreferencesResult(error=PREFERENCES_UPDATE_FAILED, error_code="VALIDATION_ERROR")
        except Exception as e:
            logger.error("preferences_update_failed", user_id=str(user_id), error_type=type(e).__name__)
            return UpdatePreferencesResult(
                error=PREFERENCES_UPDATE_FAILED,
                error_code="UPDATE_FAILED",
            )

    # --- Consent Management ---

    async def get_consent_records(self, user_id: UUID) -> list[ConsentRecord]:
        """
        Get all consent records for user.

        Args:
            user_id: User identifier

        Returns:
            List of consent records
        """
        if not self._consent_repo:
            return []
        return await self._consent_repo.get_by_user_id(user_id)

    async def record_consent(
        self,
        user_id: UUID,
        consent_type: ConsentType,
        granted: bool,
        version: str,
        ip_address: str | None = None,
        user_agent: str | None = None,
    ) -> ConsentResult:
        """
        Record consent decision.

        Business Rules:
        - Creates immutable consent record
        - Supports both grant and revoke
        - Includes audit metadata

        Args:
            user_id: User identifier
            consent_type: Type of consent
            granted: Whether consent was granted
            version: Version of consent document
            ip_address: Client IP for audit
            user_agent: Client user agent for audit

        Returns:
            ConsentResult with recorded consent or error
        """
        if not self._consent_repo:
            return ConsentResult(
                error="Consent repository not configured",
                error_code="SERVICE_UNAVAILABLE",
            )

        try:
            from uuid import uuid4

            consent = ConsentRecord(
                consent_id=uuid4(),
                user_id=user_id,
                consent_type=consent_type,
                granted=granted,
                version=version,
                ip_address=ip_address,
                user_agent=user_agent,
            )

            saved_consent = await self._consent_repo.save(consent)

            logger.info(
                "consent_recorded",
                user_id=str(user_id),
                consent_type=consent_type.value,
                granted=granted,
            )

            return ConsentResult(success=True, consent=saved_consent)

        except Exception as e:
            logger.error("consent_record_failed", user_id=str(user_id), error_type=type(e).__name__)
            return ConsentResult(
                error=CONSENT_RECORD_FAILED,
                error_code="RECORD_FAILED",
            )

    async def check_consent(
        self,
        user_id: UUID,
        consent_type: ConsentType,
    ) -> bool:
        """
        Check if user has granted specific consent.

        Args:
            user_id: User identifier
            consent_type: Type of consent to check

        Returns:
            True if consent is active, False otherwise
        """
        if not self._consent_repo:
            return False

        records = await self._consent_repo.get_by_user_id(user_id)
        for record in reversed(records):  # Check most recent first
            if record.consent_type == consent_type:
                return record.is_active()
        return False

    # --- On-Call Clinicians ---

    async def get_on_call_clinicians(self) -> list[dict[str, Any]]:
        """
        Get list of currently on-call clinicians for crisis notifications.

        Returns:
            List of clinician contact information dictionaries containing:
            - user_id: Clinician user ID
            - display_name: Clinician name
            - email: Contact email
            - phone_number: Contact phone (if available)

        Raises:
            PHIDecryptError: No on-call clinician's row can be read; that must not look like an empty list
            PHIConfigError: The encryption keys cannot be loaded
        """
        try:
            clinicians = await self._user_repo.find_on_call_clinicians()

            return [
                {
                    "user_id": str(clinician.user_id),
                    "display_name": clinician.display_name,
                    "email": clinician.email,
                    "phone_number": clinician.phone_number,
                }
                for clinician in clinicians
            ]
        except (PHIConfigError, PHIDecryptError):
            raise
        except Exception as e:
            logger.error("get_on_call_clinicians_failed", error_type=type(e).__name__)
            return []

    async def get_on_call_roster(self) -> list[ClinicianContact]:
        """
        The on-call roster for the crisis pager (IF-08), primaries before backups.

        A failed read raises: an empty list must only ever mean that nobody is on call (MVP-103).
        """
        return await self._user_repo.list_on_call_roster()

    async def get_care_team(self, user_id: UUID) -> CareTeam | None:
        """
        A patient's assigned, ACTIVE clinicians for the crisis pager (IF-08).

        Business Rules:
        - The patient's name and contact details need their latest ``crisis_contact`` consent to be granted (D-23)
        - Without that consent, or when it cannot be read, they are None and the clinicians are still returned
        - A patient whose stored details cannot be decrypted is treated like one without that consent
        - Any other failed read of the patient or the clinicians raises; it never looks like an empty care team

        Args:
            user_id: The patient's user ID

        Returns:
            The care team, or None if the user is unknown or deleted
        """
        try:
            user = await self._user_repo.get_by_id(user_id)
        except PHIDecryptError:
            # The patient exists, and their clinicians must still be paged.
            logger.error("care_team_patient_unreadable", user_id=str(user_id))
            return CareTeam(
                user_id=user_id,
                display_name=None,
                contact_email=None,
                contact_phone_e164=None,
                crisis_contact_consent=False,
                clinicians=tuple(await self._user_repo.list_care_team(user_id)),
            )
        if not user:
            return None
        clinicians = await self._user_repo.list_care_team(user_id)
        consent = await self._has_crisis_contact_consent(user_id)
        return CareTeam(
            user_id=user_id,
            display_name=user.display_name if consent else None,
            contact_email=user.email if consent else None,
            contact_phone_e164=user.phone_number if consent else None,
            crisis_contact_consent=consent,
            clinicians=tuple(clinicians),
        )

    async def _has_crisis_contact_consent(self, user_id: UUID) -> bool:
        """The patient's ``crisis_contact`` decision, read as the patient (RLS); a failed or slow read is a refusal."""
        if not self._consent_repo:
            return False
        try:
            with acting_as_user(user_id):
                async with asyncio.timeout(CONSENT_READ_TIMEOUT_SECONDS):
                    return await self._consent_repo.has_active_consent(user_id, ConsentType.CRISIS_CONTACT)
        except Exception as e:
            logger.error("crisis_contact_consent_read_failed", user_id=str(user_id), error_type=type(e).__name__)
            return False

    async def set_on_call_status(
        self,
        user_id: UUID,
        is_on_call: bool,
        *,
        backup: bool = False,
    ) -> UpdateUserResult:
        """
        Set a clinician's on-call status.

        Only an ACTIVE clinician can go on call: the pager skips every other one, so accepting them would promise
        cover that does not exist. Anyone can be taken off call.

        Args:
            user_id: Clinician user ID
            is_on_call: Whether the clinician is on-call
            backup: Whether they are a backup, paged after the primaries (always cleared when off call)

        Returns:
            UpdateUserResult indicating success or error
        """
        try:
            user = await self._user_repo.get_by_id(user_id)
            if not user:
                return UpdateUserResult(
                    error="User not found",
                    error_code="USER_NOT_FOUND",
                )

            if user.role != UserRole.CLINICIAN:
                return UpdateUserResult(
                    error="Only clinicians can be set on-call",
                    error_code="INVALID_ROLE",
                )

            if is_on_call and user.status != AccountStatus.ACTIVE:
                return UpdateUserResult(error=CLINICIAN_NOT_ACTIVE, error_code="CLINICIAN_NOT_ACTIVE")

            if not await self._user_repo.set_on_call_flags(user_id, on_call=is_on_call, backup=backup):
                return UpdateUserResult(
                    error="User not found",
                    error_code="USER_NOT_FOUND",
                )
            user.is_on_call = is_on_call

            logger.info(
                "on_call_status_changed",
                user_id=str(user_id),
                is_on_call=is_on_call,
                backup=is_on_call and backup,
            )

            return UpdateUserResult(success=True, user=user)

        except Exception as e:
            logger.error("set_on_call_status_failed", user_id=str(user_id), error_type=type(e).__name__)
            return UpdateUserResult(
                error=ON_CALL_UPDATE_FAILED,
                error_code="UPDATE_FAILED",
            )

    # --- Clinician-Patient Assignments ---

    async def assign_patient(
        self, clinician_id: UUID, patient_id: UUID, requesting_user_id: UUID, requesting_role: str,
    ) -> UpdateUserResult:
        """Assign a patient to an ACTIVE clinician (the pager skips every other one). Only admins can assign."""
        if requesting_role not in ("admin", "system"):
            return UpdateUserResult(error="Only admins can assign patients", error_code="FORBIDDEN")

        clinician = await self._user_repo.get_by_id(clinician_id)
        if not clinician or clinician.role != UserRole.CLINICIAN:
            return UpdateUserResult(error="Clinician not found", error_code="NOT_FOUND")
        if clinician.status != AccountStatus.ACTIVE:
            return UpdateUserResult(error=CLINICIAN_NOT_ACTIVE, error_code="CLINICIAN_NOT_ACTIVE")

        patient = await self._user_repo.get_by_id(patient_id)
        if not patient:
            return UpdateUserResult(error="Patient not found", error_code="NOT_FOUND")

        await self._user_repo.assign_patient_to_clinician(clinician_id, patient_id)
        logger.info("patient_assigned", clinician_id=str(clinician_id), patient_id=str(patient_id))
        return UpdateUserResult(success=True)

    async def unassign_patient(
        self, clinician_id: UUID, patient_id: UUID, requesting_user_id: UUID, requesting_role: str,
    ) -> UpdateUserResult:
        """Unassign a patient from a clinician. Only admins can unassign."""
        if requesting_role not in ("admin", "system"):
            return UpdateUserResult(error="Only admins can unassign patients", error_code="FORBIDDEN")

        success = await self._user_repo.unassign_patient_from_clinician(clinician_id, patient_id)
        if not success:
            return UpdateUserResult(error="Assignment not found", error_code="NOT_FOUND")

        logger.info("patient_unassigned", clinician_id=str(clinician_id), patient_id=str(patient_id))
        return UpdateUserResult(success=True)

    async def verify_clinician_patient_access(
        self, clinician_id: UUID, patient_id: UUID,
    ) -> bool:
        """Verify a clinician has access to a specific patient.

        Returns True if:
        - The clinician is assigned to the patient, OR
        - The user is an admin/system role (checked by caller)
        """
        return await self._user_repo.is_patient_assigned_to_clinician(
            clinician_id, patient_id,
        )

    async def get_clinician_patients(self, clinician_id: UUID) -> list[UUID]:
        """Get all patient IDs assigned to a clinician."""
        return await self._user_repo.get_assigned_patients(clinician_id)

    # --- Progress Tracking ---

    async def get_progress(self, user_id: UUID) -> UserProgress | None:
        """
        Get user progress summary by fetching data from therapy service.

        Args:
            user_id: User identifier

        Returns:
            UserProgress summary or None if user not found
        """
        user = await self._user_repo.get_by_id(user_id)
        if not user:
            return None

        # Fetch actual progress from therapy service
        therapy_progress = await self._fetch_therapy_progress(user_id)

        return UserProgress(
            user_id=user_id,
            total_sessions=therapy_progress.get("total_sessions", 0),
            completed_assessments=therapy_progress.get("assessments_completed", 0),
            streak_days=therapy_progress.get("streak_days", 0),
            total_minutes=therapy_progress.get("total_minutes", 0),
            mood_trend=therapy_progress.get("mood_trend", "stable"),
            engagement_score=therapy_progress.get("engagement_score", 0.5),
        )

    async def _fetch_therapy_progress(self, user_id: UUID) -> dict[str, Any]:
        """
        Fetch therapy progress data from the therapy service.

        Args:
            user_id: User identifier

        Returns:
            Dictionary with therapy progress data, or empty dict on failure
        """
        url = f"{self._integration_settings.therapy_service_url}/api/v1/users/{user_id}/progress"
        timeout = httpx.Timeout(self._integration_settings.request_timeout)

        try:
            headers = self._get_service_auth_headers(ServiceIdentity.THERAPY.value)
            async with httpx.AsyncClient(timeout=timeout) as client:
                response = await client.get(url, headers=headers)

                if response.status_code == 404:
                    logger.debug(
                        "no_therapy_progress_found",
                        user_id=str(user_id),
                    )
                    return {}

                response.raise_for_status()
                data = response.json()

                logger.debug(
                    "therapy_progress_fetched",
                    user_id=str(user_id),
                    total_sessions=data.get("total_sessions", 0),
                )
                return data

        except httpx.TimeoutException:
            logger.warning(
                "therapy_service_timeout",
                user_id=str(user_id),
                url=url,
            )
            return {}
        except httpx.HTTPStatusError as e:
            logger.warning(
                "therapy_service_http_error",
                user_id=str(user_id),
                status_code=e.response.status_code,
            )
            return {}
        except Exception as e:
            logger.error(
                "therapy_progress_fetch_failed",
                user_id=str(user_id),
                error_type=type(e).__name__,
            )
            return {}

    # --- Statistics ---

    def get_statistics(self) -> dict[str, int]:
        """Get service statistics."""
        return self._stats.copy()

    def reset_statistics(self) -> None:
        """Reset service statistics."""
        for key in self._stats:
            self._stats[key] = 0
