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
from collections.abc import Awaitable, Callable, Sequence
from contextlib import AbstractAsyncContextManager
from dataclasses import dataclass, field
from datetime import timedelta
from typing import TYPE_CHECKING, Any
from urllib.parse import urlencode, urlsplit
from uuid import UUID, uuid4

import asyncpg
import httpx
import structlog
from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

from solace_common.request_context import acting_as_user
from solace_events.errors import NonRetryableEventError
from solace_events.schemas import (
    BaseEvent,
    ConsentChangedKafkaEvent,
    EventMetadata,
    UserDeletedKafkaEvent,
    UserErasureCompletedKafkaEvent,
)
from solace_infrastructure.gdpr.erasure import ErasureIncomplete
from solace_infrastructure.runtime import is_strict_environment
from solace_security import audit_runtime
from solace_security.audit import AuditEventType, AuditOutcome
from solace_security.phi_codec import PHIConfigError, PHIDecryptError
from solace_security.service_auth import service_auth_headers

from .consent import ConsentPolicySettings, ConsentStatus, evaluate_consent_status
from .entities import User, UserPreferences
from .erasure import (
    EXPECTED_ERASURE_SERVICES,
    ErasureStatus,
    build_user_data_erasure,
    erased_stores_details,
    noting_erased_stores,
    repeat_due_erasures,
    unfinished,
)
from .value_objects import AccountStatus, CareAssignment, CareTeam, ClinicianContact, ConsentRecord, ConsentType, UserRole

if TYPE_CHECKING:
    from solace_events.service_plane import ServiceEventPlane
    from solace_infrastructure.gdpr.erasure import UserDataErasure

    from ..infrastructure.mfa_repository import MFARepository
    from ..infrastructure.oauth_account_repository import OAuthAccountRepository
    from ..password_reset import PasswordResetTokenStore
    from ..infrastructure.repository import (
        AccountTokenRepository,
        ConsentRepository,
        ErasureRequestRepository,
        ExternalIdentity,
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
NOT_ADMITTED = "NOT_ADMITTED"  # the code of a registration that no operator admitted; no answer has it
ACCOUNT_SETUP_FAILED = "Account setup failed"
PREFERENCES_UPDATE_FAILED = "Preferences update failed"
CONSENT_RECORD_FAILED = "Consent could not be recorded"
CONSENT_VERSION_MISMATCH = "This is not the current version of the document"
ON_CALL_UPDATE_FAILED = "On-call update failed"
CLINICIAN_NOT_ACTIVE = "The clinician's account is not active"
PHONE_SET_BY_OPERATOR = "The phone number of a clinician or admin is set by an operator"
STILL_ON_CALL = "You are on call. Ask an admin to take you off call first"

# The roles only an operator can create (D-13), and how long their one-time set-password link works.
PRIVILEGED_ROLES = frozenset({UserRole.CLINICIAN, UserRole.ADMIN})
ACCOUNT_SETUP_TTL = timedelta(hours=72)

# After one of these nobody knows how a statement ended. Every other error of the server ended its transaction.
_NO_ANSWER = (
    OSError, asyncpg.PostgresConnectionError, asyncpg.AdminShutdownError, asyncpg.CrashShutdownError,
    asyncpg.InterfaceError,
)

# The crisis pager gives up on a care-team lookup after 3 s. A consent read that stalls gets this share of it,
# so the clinicians, already read by then, still arrive.
CONSENT_READ_TIMEOUT_SECONDS = 1.0

# Why an account was erased, as it is stored, published and logged. The user's own words never are.
ERASURE_REASONS = frozenset({"user_request", "admin_request"})


# "Hi there,": the greeting of a mail that anybody can cause (WS-14.F5). It never carries the stored name: that can be
# what a stranger typed at registration, and one click on our own verification link does not make it its reader's.
NEUTRAL_GREETING_NAME = "there"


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
    """Result of user creation operation. ``user_id`` names, after CREATE_FAILED, an account that may be stored all the same."""
    success: bool = False
    user: User | None = None
    user_id: UUID | None = None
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
    """Result of user deletion operation. ``erasure_request_id`` names the erasure in the other services."""
    success: bool = False
    error: str | None = None
    error_code: str | None = None
    erasure_request_id: UUID | None = None


@dataclass
class PasswordChangeResult:
    """Result of password change operation. ``user_id`` names the account that a set-password link opened."""
    success: bool = False
    user_id: UUID | None = None
    error: str | None = None
    error_code: str | None = None


@dataclass
class EmailVerificationResult:
    """Result of email verification operation. ``user_id`` is the account whose link was used, also when a later step failed."""
    success: bool = False
    user_id: UUID | None = None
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
    """Result of consent recording operation. ``unconfirmed``: it failed, and the decision may be stored all the same."""
    success: bool = False
    consent: ConsentRecord | None = None
    error: str | None = None
    error_code: str | None = None
    current_version: str | None = None  # of the document, when the grant was for another one
    unconfirmed: bool = False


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
        http_client_factory: Callable[[], AbstractAsyncContextManager[httpx.AsyncClient]] | None = None,
        erasure_request_repository: ErasureRequestRepository | None = None,
        event_plane: ServiceEventPlane | None = None,
        erase_events: Callable[[UUID], Awaitable[int]] | None = None,
        oauth_account_repository: OAuthAccountRepository | None = None,
        mfa_repository: MFARepository | None = None,
        password_reset_store: PasswordResetTokenStore | None = None,
        strict: bool = False,
        consent_policy: ConsentPolicySettings | None = None,
        admitted_only: bool = False,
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
            http_client_factory: The client of one email, as a context. ``main`` lends one client to all of them: without a
                factory each email builds its own, and that holds every other request up
            erasure_request_repository: Erasure requests and what each service reported (MVP-029)
            event_plane: Publishes ``user.deleted`` in the transaction of the erasure request, and
                ``user.consent_changed``
            erase_events: Deletes this service's event rows about a user
            oauth_account_repository: The links to external accounts, which begin and end with the account
            mfa_repository: The second factors, which end with the account
            password_reset_store: The password reset links, which are erased with the account
            strict: Refuse an erasure that the other services would not hear of
            consent_policy: The document version that the required consents must have
            admitted_only: Give an account only to an address that an operator admitted (REGISTRATION_ADMISSION=list)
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
        self._erasure_requests = erasure_request_repository
        self._event_plane = event_plane
        self._erase_events = erase_events
        self._oauth_accounts = oauth_account_repository
        self._mfa_factors = mfa_repository
        self._password_resets = password_reset_store
        self._strict = strict
        self._consent_policy = consent_policy or ConsentPolicySettings()
        self._admitted_only = admitted_only

        # GDPR right-to-erasure orchestrator (REV-17), built lazily on first use.
        self._user_data_erasure: UserDataErasure | None = None

        # Statistics tracking
        self._stats = {
            "users_created": 0,
            "users_updated": 0,
            "users_deleted": 0,
            "password_changes": 0,
            "email_verifications": 0,
        }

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
        external_identity: ExternalIdentity | None = None,
    ) -> CreateUserResult:
        """
        Create a new user account.

        Business Rules:
        - Email must be unique; the insert alone decides it, so that a store which only reads, or cannot decrypt the
          stored row, gives a known address the same result as a new one (MVP-217)
        - The user, the default preferences and the link to an external identity are saved together or not at all
          (MVP-106, WS-14.F4)
        - With ``admitted_only`` an address that no operator admitted is NOT_ADMITTED, known or not, and nothing is stored
          (WS-14.F7). A withdrawn admission does not close an account that exists
        - Password must already be hashed by caller
        - Initial status is PENDING_VERIFICATION
        - A one-time verification token is issued and emailed once the account is saved
        - A value that no account may hold is CREATE_FAILED, whether or not the address is known (MVP-217)
        - The caller writes the audit row of the result. One that is cancelled gets none, so that row is written here

        Args:
            email: User email (will be normalized)
            password_hash: Pre-hashed password
            display_name: User display name
            timezone: User timezone (IANA format)
            locale: User locale (ll or ll-CC)
            role: Initial user role
            send_verification_email: False if the caller sends it itself, with ``send_verification_email``
            external_identity: The identity that signs in to the account; IDENTITY_LINKED if it has an account already

        Returns:
            CreateUserResult with user or error
        """
        # Imported here: infrastructure.repository imports this package.
        from ..infrastructure.oauth_account_repository import OAuthSubjectAlreadyLinked
        from ..infrastructure.repository import AddressNotAdmitted, DuplicateEntityError

        new_id: UUID | None = None
        try:
            if external_identity is not None and self._oauth_accounts is None:
                raise RuntimeError("there is no store for the link")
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

            # Persist the user with default preferences and the link, in one transaction. Registration has
            # no authenticated request, and user_preferences is under per-user RLS, so the rows are
            # written as the new user (MVP-034, MVP-106).
            extra: dict[str, Any] = {} if external_identity is None else {
                "external_identity": external_identity, "oauth_account_repository": self._oauth_accounts}
            if self._admitted_only:
                extra["admitted_only"] = True
            new_id = user.user_id  # set before the insert: a lost reply can follow a commit
            with acting_as_user(user.user_id):
                saved_user = await self._user_repo.save_with_preferences(
                    user,
                    UserPreferences(user_id=user.user_id),
                    preferences_repository=self._prefs_repo,
                    **extra,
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

        except AddressNotAdmitted:
            logger.info("registration_not_admitted")
            return CreateUserResult(
                error=REGISTRATION_FAILED,
                error_code=NOT_ADMITTED,
            )
        except DuplicateEntityError:
            # The unique index refused the address: it is known, or a signup at the same moment took it.
            return CreateUserResult(
                error="Email already registered",
                error_code="EMAIL_EXISTS",
            )
        except OAuthSubjectAlreadyLinked:
            # Another sign-up of the same person was first, perhaps under another address.
            return CreateUserResult(
                error=REGISTRATION_FAILED,
                error_code="IDENTITY_LINKED",
            )
        except asyncio.CancelledError:
            if new_id is not None:
                await self._audit_cancelled(AuditEventType.SECURITY_EVENT, "create_user", new_id)
            raise
        except Exception as e:
            logger.error("user_creation_failed", error_type=type(e).__name__)
            return CreateUserResult(
                user_id=new_id,
                error=REGISTRATION_FAILED,
                error_code="CREATE_FAILED",
            )

    @staticmethod
    async def _audit_cancelled(
        event_type: AuditEventType, action: str, user_id: UUID | None, *, stores: str | None = None,
    ) -> None:
        """The row of a change of an account that was cancelled once its store call had begun: it may be stored, and the
        route, which writes every other row, never hears of it (WS-13.F6). ``user_id`` is None when nobody knows it.
        ``stores`` names one whose rows may be gone with the change."""
        account = None if user_id is None else str(user_id)
        await audit_runtime.bounded(audit_runtime.audit(
            event_type, actor_id=account or "anonymous", actor_type="user", action=action, outcome=AuditOutcome.ERROR,
            resource_type="user_account", resource_id=account, subject_user_id=account,
            details={"reason_code": "cancelled"} | ({} if stores is None else {"stores": stores}),
        ))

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
            ProvisioningCancelled: the task was cancelled; removing the new account was tried first. Cancelled during
                that removal, also of a failed run, it names the account, which may still exist
        """
        # Imported here: infrastructure.repository imports this package.
        from ..infrastructure.repository import DuplicateEntityError

        if role not in PRIVILEGED_ROLES or ((on_call or backup) and role != UserRole.CLINICIAN):
            return ProvisionResult(error=PROVISIONING_FAILED, error_code="INVALID_ROLE")
        if self._password_service is None or self._account_tokens is None:
            return ProvisionResult(error=PROVISIONING_FAILED, error_code="SERVICE_UNAVAILABLE")

        new_id: UUID | None = None
        saved = False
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
            saved = True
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
            raise ProvisioningCancelled(await self._remove_unfinished_account(new_id)) from None
        except Exception as e:
            logger.error("privileged_account_provisioning_failed", error_type=type(e).__name__)
            no_answer = not saved and isinstance(e, _NO_ANSWER)  # the insert can still be on its way
            if not saved and not no_answer and isinstance(e, asyncpg.PostgresError):
                left = None  # the database refused the insert, and with it the whole account
            else:
                left = await self._remove_unfinished_account(new_id, may_arrive=no_answer)
            return ProvisionResult(user_id=left, error=PROVISIONING_FAILED, error_code="PROVISION_FAILED")

    async def _remove_unfinished_account(self, user_id: UUID | None, *, may_arrive: bool = False) -> UUID | None:
        """Delete an account whose provisioning did not finish, if there is one; its ID if it could not be deleted.

        ``may_arrive``: also its ID if there is none, because the database can finish the insert after this look.

        Raises:
            ProvisioningCancelled: Ctrl-C during the removal, which is not protected from it; it names the account,
                which can be left (see the runbook)
        """
        if user_id is None:
            return None
        try:
            removed = await self._user_repo.delete(user_id)
            return user_id if may_arrive and not removed else None
        except asyncio.CancelledError:
            raise ProvisioningCancelled(user_id) from None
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
        - An empty ``phone_number`` removes the number. That of a clinician or admin is the operator's to set (WS-14.F7):
          crisis pages go to it, and whoever asks for a reset of their second factor is called back on it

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
            allowed_fields = {"display_name", "timezone", "locale", "avatar_url", "bio", "phone_number"}
            filtered_updates = {
                k: v for k, v in updates.items()
                if k in allowed_fields and v is not None
            }

            if not filtered_updates:
                return UpdateUserResult(success=True, user=user)

            if "phone_number" in filtered_updates and user.role in PRIVILEGED_ROLES:
                return UpdateUserResult(error=PHONE_SET_BY_OPERATOR, error_code="PHONE_SET_BY_OPERATOR")

            # Validate the updates using entity method, and store them as the entity normalizes them. A phone number that
            # is removed is "" for the store: None would leave it alone.
            user.update_profile(**filtered_updates)
            filtered_updates = {k: "" if k == "phone_number" and not v else getattr(user, k) for k, v in filtered_updates.items()}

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

    async def set_staff_phone(self, user_id: UUID, phone_e164: str) -> UpdateUserResult:
        """
        Change the phone number of a clinician or admin.

        Only the operator CLI calls this (``scripts.provision_clinician set-phone``); no route may, for the reason that
        :meth:`update_user` gives (WS-14.F7). The number of anybody else is theirs to set.

        Args:
            user_id: The clinician or admin
            phone_e164: Phone number, already validated as E.164

        Returns:
            UpdateUserResult with the updated user, or USER_NOT_FOUND or INVALID_ROLE

        Raises:
            Exception: The store failed or did not answer; the number may be changed
        """
        user = await self._user_repo.get_by_id(user_id)
        if user is None:
            return UpdateUserResult(error="User not found", error_code="USER_NOT_FOUND")
        if user.role not in PRIVILEGED_ROLES:
            return UpdateUserResult(error="This is no clinician or admin", error_code="INVALID_ROLE")
        updated_user = await self._user_repo.update_profile(user_id, phone_number=phone_e164)
        self._stats["users_updated"] += 1
        logger.info("staff_phone_changed", user_id=str(user_id))
        return UpdateUserResult(success=True, user=updated_user)

    def _get_user_data_erasure(self) -> "UserDataErasure":
        """Lazily build the service's GDPR right-to-erasure orchestrator (REV-17).

        The orchestrator registers this service's PHI stores once and is reused
        across calls; each :meth:`UserDataErasure.erase` run is stateless. The
        users row is not one of them: :meth:`delete_user` anonymises it last.
        """
        if self._user_data_erasure is None:
            self._user_data_erasure = build_user_data_erasure(
                self._user_repo,
                self._prefs_repo,
                account_token_repository=self._account_tokens,
                password_reset_store=self._password_resets,
                erase_events=self._erase_events,
            )
        return self._user_data_erasure

    async def _account_exists(self, user_id: UUID) -> bool:
        """Whether there is a live account. One whose PII cannot be decrypted counts.

        The users row outlives the account, and an access token can too, so no foreign key and no token stops a
        write for an erased user. No later deletion removes it: ``delete_user`` then answers USER_NOT_FOUND.
        """
        try:
            return await self._user_repo.get_by_id(user_id) is not None
        except PHIDecryptError:
            logger.warning("account_unreadable", user_id=str(user_id))
            return True

    async def _is_on_call(self, user_id: UUID) -> bool:
        """Whether the pager would reach them. It skips a row that cannot be decrypted, so nobody is lost with that one."""
        try:
            user = await self._user_repo.get_by_id(user_id)
        except PHIDecryptError:
            return False
        return user is not None and user.is_on_call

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
          NEVER reported as success). The stores are hard-deleted.
        - The users row is anonymized last, and only after every store succeeded
          (RETAINED for FK integrity + legal/audit retention). After a failure the
          account is therefore still live, and the same call again finishes the job.
        - The links to external accounts go in that last step as well: one can be the
          user's only way in, so it stays while the account does (WS-14.F4). So does
          the second factor: without it a password alone would open the account (MVP-344).
        - That last step, the erasure request and ``user.deleted``, which tells the
          other services to erase, commit together or not at all (MVP-029).
        - Without a request repository or an event plane no other service would hear
          of it: refused in strict, before anything is erased; local only elsewhere.
        - Nobody who is on call deletes their own account: the crisis pages would go to nobody, and nobody would know. An
          admin takes them off call first (WS-14.F7). An operator's ``admin_request`` is not asked that.
        - An account whose PII cannot be decrypted is erased like any other.
        - All sessions should be revoked by caller.
        - An erasure that began and did not finish leaves an audit row too, never one of success (WS-13.F5). That goes
          for a cancelled one as well, which still raises ``CancelledError``.

        Args:
            user_id: User identifier
            reason: ``user_request`` or ``admin_request``; anything else counts as ``user_request``

        Returns:
            DeleteUserResult with the id of the erasure request, or an error
        """
        # Callers can pass the user's own words, which must not be stored, published or logged.
        reason = reason if reason in ERASURE_REASONS else "user_request"
        erased_stores: dict[str, int] | None = None  # what is gone for good, once the erasure has run
        emptied: dict[str, int] | None = None  # the same for one that is cancelled; None before it begins and with its row
        request_id: UUID | None = None
        try:
            # Preserve the existing 404/not-found contract before erasing.
            if not await self._account_exists(user_id):
                return DeleteUserResult(
                    error="User not found",
                    error_code="USER_NOT_FOUND",
                )

            if reason == "user_request" and await self._is_on_call(user_id):
                logger.warning("account_deletion_refused_on_call", user_id=str(user_id))
                return DeleteUserResult(error=STILL_ON_CALL, error_code="ON_CALL")

            fanout = self._erasure_requests is not None and self._event_plane is not None
            if not fanout and self._strict:
                logger.error("erasure_fanout_unavailable", user_id=str(user_id))
                return DeleteUserResult(error=ACCOUNT_DELETION_FAILED, error_code="DELETE_FAILED")

            # Drive every registered PHI store, as the user: under RLS a delete without that
            # context removes nothing and reports success. On partial failure the shared
            # contract raises ErasureIncomplete (caught below) and the users row stays as it is.
            with acting_as_user(user_id), noting_erased_stores() as emptied:
                report = await self._get_user_data_erasure().erase(str(user_id))

            erased_stores = emptied = report.deleted
            stores = dict(report.deleted)  # the last step adds the rows that it deletes
            request_id = uuid4() if fanout else None
            if request_id is not None:
                erased = await self._finalize_erasure(user_id, request_id, reason, stores)
            else:
                logger.warning("erasure_fanout_unavailable", user_id=str(user_id))
                erased = await self._finish_local_erasure(user_id, stores)
            if not erased:
                emptied = None
                await self._audit_deletion(user_id, reason, erased_stores, outcome=AuditOutcome.PARTIAL,
                                           reason_code="account_gone")
                return DeleteUserResult(
                    error="User not found",
                    error_code="USER_NOT_FOUND",
                )

            # The audit record attests the whole erasure, so it comes after the users row.
            logger.info(
                "gdpr_erasure_audit",
                user_id=str(user_id),
                request_id=str(request_id) if request_id else None,
                reason=reason,
                stores={**stores, "user_profile": 1},
                total_deleted=sum(stores.values()) + 1,
            )

            # Update statistics
            self._stats["users_deleted"] += 1

            logger.info(
                "user_deleted",
                user_id=str(user_id),
                reason=reason,
            )

        except asyncio.CancelledError as e:  # by a stop of the service, or raised by a client by itself
            if emptied is not None:
                logger.error("user_deletion_failed", user_id=str(user_id), error_type=type(e).__name__)
                # The row is a task of its own, so it goes on without this one.
                await self._audit_deletion(user_id, reason, emptied, outcome=unfinished(emptied),
                                           reason_code="cancelled", request_id=request_id)
            raise
        except Exception as e:
            logger.error("user_deletion_failed", user_id=str(user_id), error_type=type(e).__name__)
            if isinstance(e, ErasureIncomplete):
                await self._audit_deletion(user_id, reason, e.report.deleted, reason_code="store_failed",
                                           outcome=unfinished(e.report.deleted))
            elif erased_stores is not None:
                # With the id: the commit may have worked and only its answer be lost.
                await self._audit_deletion(user_id, reason, erased_stores, outcome=AuditOutcome.PARTIAL,
                                           reason_code="last_step_failed", request_id=request_id)
            return DeleteUserResult(
                error=ACCOUNT_DELETION_FAILED,
                error_code="DELETE_FAILED",
            )

        await self._audit_deletion(user_id, reason, stores, outcome=AuditOutcome.SUCCESS, request_id=request_id)
        return DeleteUserResult(success=True, erasure_request_id=request_id)

    @staticmethod
    async def _audit_deletion(
        user_id: UUID, reason: str, stores: dict[str, int], *, outcome: AuditOutcome, reason_code: str | None = None,
        request_id: UUID | None = None,
    ) -> None:
        """The row of a deletion, with the stores that it erased. The row of the users table is not among them: it is
        anonymised, not erased."""
        by_user = reason == "user_request"
        # A second at most: the caller still has to end the user's sessions.
        await audit_runtime.bounded(audit_runtime.audit(
            AuditEventType.ACCOUNT_DELETED, actor_id=str(user_id) if by_user else "user-service",
            actor_type="user" if by_user else "system", action="delete_user", outcome=outcome,
            resource_type="user_account", resource_id=str(user_id), subject_user_id=str(user_id),
            details=erased_stores_details(stores, request_id=request_id, reason_code=reason_code),
        ))

    async def _finish_local_erasure(self, user_id: UUID, stores: dict[str, int]) -> bool:
        """Anonymise the user and delete the links and the second factor together, without a request; False if the user is
        gone."""
        if self._oauth_accounts is None and self._mfa_factors is None:
            return await self._user_repo.anonymize(user_id)
        deleted = await self._user_repo.anonymize_with_links(
            user_id, oauth_account_repository=self._oauth_accounts, mfa_repository=self._mfa_factors)
        if deleted is None:
            return False
        stores.update(deleted)
        return True

    async def _finalize_erasure(
        self, user_id: UUID, request_id: UUID, reason: str, local_stores: dict[str, int],
    ) -> bool:
        """Anonymise the user, delete the links and the second factor, store the request and publish ``user.deleted``
        together; False if the user is gone."""
        event = UserDeletedKafkaEvent(
            user_id=user_id,
            reason=reason,
            metadata=EventMetadata(correlation_id=request_id, source_service="user-service"),
        )

        async def _publish(conn: Any) -> None:
            await self._event_plane.publish(event, conn=conn)

        return await self._erasure_requests.finalize(
            user_id,
            request_id=request_id,
            reason=reason,
            local_stores=local_stores,
            expected_services=EXPECTED_ERASURE_SERVICES,
            publish=_publish,
            user_repository=self._user_repo,
            oauth_account_repository=self._oauth_accounts,
            mfa_repository=self._mfa_factors,
        )

    async def handle_erasure_completed(self, event: BaseEvent) -> None:
        """
        Record that a service erased a deleted user's data (``user.erasure.completed``, MVP-029).

        An event of another type, or of a service that the request does not wait for, changes nothing. A database
        error propagates, so that the consumer tries again.

        Raises:
            NonRetryableEventError: there is no such request, or it is about another user
        """
        if not isinstance(event, UserErasureCompletedKafkaEvent):
            return
        requests, request_id, service = self._erasure_requests, event.erasure_request_id, event.service_name
        request = await requests.get_status(request_id) if requests is not None else None
        if requests is None or request is None:
            raise NonRetryableEventError(f"no erasure request {request_id}")
        if request.user_id != event.user_id:
            raise NonRetryableEventError(f"erasure request {request_id} is about another user")
        if service not in request.services:
            logger.warning("erasure_completion_unexpected_service", request_id=str(request_id), service=service)
            return
        status = await requests.record_completion(request_id, service, event.stores, event.completed_at)
        logger.info(
            "erasure_completion_recorded",
            request_id=str(request_id),
            service=service,
            status=status.status if status else None,
        )

    async def get_erasure_status(self, request_id: UUID) -> ErasureStatus | None:
        """The status of an erasure request, or None if it is unknown. The caller must be an admin."""
        return await self._erasure_requests.get_status(request_id) if self._erasure_requests is not None else None

    async def repeat_due_erasures(self, delays: Sequence[timedelta]) -> int:
        """Repeat the erasures that are due, for data stored after them; returns the number of repeats published."""
        if self._erasure_requests is None or self._event_plane is None:
            return 0  # ``delete_user`` made no request either
        return await repeat_due_erasures(
            self._erasure_requests, self._event_plane, self._get_user_data_erasure(), delays)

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
        - The links to external accounts end with the old password (WS-08.F5)
        - All sessions should be revoked by caller

        Args:
            user_id: User identifier
            current_password: Current password (plaintext)
            new_password_hash: New password (pre-hashed)

        Returns:
            PasswordChangeResult indicating success or error
        """
        begun = False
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

            if self._oauth_accounts is None:  # nobody could end the links
                return PasswordChangeResult(
                    error="Account links not configured",
                    error_code="SERVICE_UNAVAILABLE",
                )

            # Persist the password, unless the account or its password changed since the read
            begun = True
            if await self._user_repo.change_password(
                user_id, old_hash=user.password_hash, new_hash=new_password_hash,
                oauth_account_repository=self._oauth_accounts,
            ) is None:
                if await self._user_repo.get_by_id(user_id) is None:
                    return PasswordChangeResult(error="User not found", error_code="USER_NOT_FOUND")
                logger.warning("password_change_refused", user_id=str(user_id))
                return PasswordChangeResult(error=PASSWORD_CHANGE_FAILED, error_code="CHANGE_FAILED")

            # Update statistics
            self._stats["password_changes"] += 1

            logger.info("password_changed", user_id=str(user_id))

            return PasswordChangeResult(success=True)

        except asyncio.CancelledError:
            if begun:
                await self._audit_cancelled(
                    AuditEventType.AUTH_PASSWORD_CHANGED, "change_password", user_id, stores="oauth_accounts")
            raise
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
            return PasswordChangeResult(success=True, user_id=user_id)

        except asyncio.CancelledError:
            await self._audit_cancelled(AuditEventType.AUTH_PASSWORD_CHANGED, "complete_account_setup", None)
            raise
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
        verified_id: UUID | None = None
        begun = False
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
            begun = True
            completed = await self._account_tokens.complete_email_verification(
                token, user_id=user_id, user_repository=self._user_repo,
            )
            if completed is None:
                return invalid_token
            user_id, newly_verified = completed
            if not newly_verified:
                return already_verified
            verified_id = user_id

            # Update statistics
            self._stats["email_verifications"] += 1

            # Publish domain event
            if self._event_publisher:
                await self._event_publisher.publish_email_verified(user_id)

            logger.info("email_verified", user_id=str(user_id))

            return EmailVerificationResult(success=True, user_id=verified_id)

        except asyncio.CancelledError:
            if begun:  # not with the ``user_id`` of the request, which anybody can send
                await self._audit_cancelled(AuditEventType.SECURITY_EVENT, "verify_email", verified_id)
            raise
        except Exception as e:
            logger.error("email_verification_failed", user_id=str(user_id), error_type=type(e).__name__)
            return EmailVerificationResult(
                user_id=verified_id,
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
            email=user.email, token=token, user_id=user.user_id
        )
        return token, sent

    async def _send_verification_email(
        self,
        email: str,
        token: str,
        *,
        user_id: UUID,
    ) -> bool:
        """
        Send verification email via notification service.

        It never names the account: the address is not verified yet, so its reader may know nothing of it.

        Args:
            email: Recipient email address
            token: Verification token
            user_id: User the token belongs to

        Returns:
            True if the notification service accepted the email, False otherwise
        """
        query = urlencode({"user_id": str(user_id), "token": token})
        verification_link = f"{self._integration_settings.frontend_url.rstrip('/')}/verify-email?{query}"

        return await self._send_account_email(email, "email_verification", {
            "display_name": NEUTRAL_GREETING_NAME,
            "verification_link": verification_link,
            "expiry_hours": self._verification_token_expiry_hours,
        }, log_name="verification_email")

    async def send_account_exists_email(self, user: User) -> bool:
        """
        Tell the owner of an account that somebody tried to register their address again (MVP-217).

        Nothing the caller of register typed goes into the mail: they need not be the owner. Nor does the stored name,
        which an earlier caller can have typed: see ``NEUTRAL_GREETING_NAME``.

        Args:
            user: The stored account

        Returns:
            True if the notification service accepted the email, False otherwise
        """
        return await self._send_account_email(user.email, "account_exists", {
            "display_name": NEUTRAL_GREETING_NAME,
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

        Only the fields that are given are written, so a change that another request makes at the same moment stays.
        Refused for an account that is deleted or does not exist: see :meth:`_account_exists`.

        Args:
            user_id: User identifier
            **updates: Preference field updates

        Returns:
            UpdatePreferencesResult with updated preferences or error
        """
        # Imported here: infrastructure.repository imports this package.
        from ..infrastructure.repository import EntityNotFoundError

        try:
            if not await self._account_exists(user_id):
                return UpdatePreferencesResult(error="User not found", error_code="USER_NOT_FOUND")

            # Every step runs as the preferences' owner (per-user RLS, MVP-034). Read as anyone else, an
            # existing row is hidden, and the default create below would reset the user's stored choices.
            with acting_as_user(user_id):
                preferences = await self._prefs_repo.get_by_user_id(user_id)
                if not preferences:
                    # Create default preferences if not exists; a row stored meanwhile stays, and comes back.
                    preferences = await self._prefs_repo.save(UserPreferences(user_id=user_id))

                # Validate the updates using the entity method, and store them as the entity normalizes them
                filtered_updates = {k: v for k, v in updates.items() if v is not None}
                if filtered_updates:
                    preferences.update(**filtered_updates)
                    filtered_updates = {k: getattr(preferences, k) for k in filtered_updates}

                # Persist only these fields
                updated_prefs = await self._prefs_repo.update(user_id, filtered_updates)

            logger.info(
                "preferences_updated",
                user_id=str(user_id),
                fields=list(filtered_updates.keys()),
            )

            return UpdatePreferencesResult(success=True, preferences=updated_prefs)

        except EntityNotFoundError:
            # Erased since the check above; the row was not written.
            return UpdatePreferencesResult(error="User not found", error_code="USER_NOT_FOUND")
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

    async def get_consent_status(self, user_id: UUID) -> ConsentStatus:
        """
        Whether the user gave every consent that chat needs, at the current document version (MVP-100).

        The records are read as the user: at login and refresh no user is set, and row level security would then
        show none. Without a consent store nothing was given; a failed read raises.
        """
        records: list[ConsentRecord] = []
        if self._consent_repo:
            with acting_as_user(user_id):
                records = await self._consent_repo.get_by_user_id(user_id)
        return evaluate_consent_status(records, document_version=self._consent_policy.document_version)

    async def get_consent_claim(self, user_id: UUID) -> dict[str, object]:
        """The ``cns`` claim of the user's access tokens (IF-08): see :meth:`get_consent_status`."""
        status = await self.get_consent_status(user_id)
        return {"ok": status.ok, "version": status.version}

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
        - The store sets the time of the record: later than every earlier decision of the user on that type
        - A required consent is granted at the current document version only; a revocation takes any version
        - A stored change is published as ``user.consent_changed``; if that fails, the record stays
        - Refused for an account that is deleted or does not exist: see :meth:`_account_exists`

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

        # Imported here: infrastructure.repository imports this package.
        from ..infrastructure.repository import EntityNotFoundError

        begun = False
        try:
            if not await self._account_exists(user_id):
                return ConsentResult(error="User not found", error_code="USER_NOT_FOUND")

            if granted and consent_type.is_required() and version != self._consent_policy.document_version:
                return ConsentResult(error=CONSENT_VERSION_MISMATCH, error_code="CONSENT_VERSION_MISMATCH",
                                     current_version=self._consent_policy.document_version)

            consent = ConsentRecord(
                consent_id=uuid4(),
                user_id=user_id,
                consent_type=consent_type,
                granted=granted,
                version=version,
                ip_address=ip_address,
                user_agent=user_agent,
            )

            begun = True
            saved_consent = await self._consent_repo.save(consent)

            logger.info(
                "consent_recorded",
                user_id=str(user_id),
                consent_type=consent_type.value,
                granted=granted,
            )
            await self._publish_consent_changed(saved_consent)

            return ConsentResult(success=True, consent=saved_consent)

        except EntityNotFoundError:
            # Erased since the check above; the record was not written.
            return ConsentResult(error="User not found", error_code="USER_NOT_FOUND")
        except Exception as e:
            logger.error("consent_record_failed", user_id=str(user_id), error_type=type(e).__name__)
            return ConsentResult(
                error=CONSENT_RECORD_FAILED,
                error_code="RECORD_FAILED",
                unconfirmed=begun,
            )

    async def _publish_consent_changed(self, consent: ConsentRecord) -> None:
        """Tell the other services about a stored record. A failure is logged and nothing else."""
        if self._event_plane is None:
            return
        try:
            await self._event_plane.publish(ConsentChangedKafkaEvent(
                user_id=consent.user_id,
                consent_type=consent.consent_type.value,
                action="granted" if consent.granted else "revoked",
                metadata=EventMetadata(source_service="user-service"),
            ))
        except Exception as e:
            logger.error("consent_event_publish_failed", user_id=str(consent.user_id),
                         consent_id=str(consent.consent_id), error_type=type(e).__name__)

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

    async def count_on_call_primaries(self) -> int:
        """How many people the crisis pager would call first (WS-14.F7). A failed read raises: 0 means that there is nobody."""
        return sum(not clinician.is_backup for clinician in await self.get_on_call_roster())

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

        if not await self._user_repo.assign_patient_to_clinician(clinician_id, patient_id):
            # One of them was erased since the reads above.
            return UpdateUserResult(error="Clinician or patient not found", error_code="NOT_FOUND")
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
            return UpdateUserResult(error="Assignment not found", error_code="ASSIGNMENT_NOT_FOUND")

        logger.info("patient_unassigned", clinician_id=str(clinician_id), patient_id=str(patient_id))
        return UpdateUserResult(success=True)

    async def list_assignments(
        self, *, clinician_id: UUID | None = None, patient_id: UUID | None = None, limit: int, offset: int = 0,
    ) -> list[CareAssignment]:
        """The assignments of a clinician or of a patient, the oldest first (WS-14.F7). A failed read raises."""
        return await self._user_repo.list_assignments(
            clinician_id=clinician_id, patient_id=patient_id, limit=limit, offset=offset)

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

    # --- Statistics ---

    def get_statistics(self) -> dict[str, int]:
        """Get service statistics."""
        return self._stats.copy()

    def reset_statistics(self) -> None:
        """Reset service statistics."""
        for key in self._stats:
            self._stats[key] = 0
