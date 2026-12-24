"""
Solace-AI User Service - Domain Layer.

Public API for the User Service domain layer.
Exports domain entities, value objects, and services.
"""
from .consent import ConsentPolicySettings, ConsentStatus, evaluate_consent_status
from .entities import User, UserPreferences
from .value_objects import (
    REQUIRED_CONSENTS,
    AccountStatus,
    ConsentRecord,
    ConsentType,
    DisplayName,
    EmailAddress,
    Locale,
    PasswordPolicy,
    Timezone,
    UserRole,
)

__all__ = [
    # Entities
    "User",
    "UserPreferences",
    # Value Objects
    "UserRole",
    "AccountStatus",
    "ConsentType",
    "ConsentRecord",
    "EmailAddress",
    "DisplayName",
    "Timezone",
    "Locale",
    "PasswordPolicy",
    # Consent Policy
    "REQUIRED_CONSENTS",
    "ConsentPolicySettings",
    "ConsentStatus",
    "evaluate_consent_status",
]
