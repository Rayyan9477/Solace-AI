"""
Solace-AI User Service - Consent Policy.

Which consents chat needs, and whether a user's consent records give them (MVP-100, D-23). The records are written
and read by ``UserService``; the answer reaches the other services as the ``cns`` claim of the access token.

Architecture Layer: Domain
Principles: Clean Architecture, HIPAA Compliance, GDPR Compliance
Compliance: Consent must be freely given, specific, informed, unambiguous
"""
from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import UTC, datetime

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from .value_objects import REQUIRED_CONSENTS, ConsentRecord, ConsentType

# The versions a consent record can hold; use it with ``fullmatch``.
_DOCUMENT_VERSION = re.compile(r"[0-9]+\.[0-9]+(\.[0-9]+)?")


class ConsentPolicySettings(BaseSettings):
    """The version of the legal documents that users have to accept."""

    # At most 20 characters: the column of the consent records holds no more.
    document_version: str = Field(default="1.0", max_length=20, description="Current version of the consent documents")

    model_config = SettingsConfigDict(env_prefix="USER_SERVICE_CONSENT_", env_file=".env", extra="ignore")

    @field_validator("document_version")
    @classmethod
    def _is_a_version(cls, v: str) -> str:
        """No record could match another format, so chat would stay closed for everybody."""
        if not _DOCUMENT_VERSION.fullmatch(v):
            raise ValueError("USER_SERVICE_CONSENT_DOCUMENT_VERSION must be X.Y or X.Y.Z")
        return v


@dataclass(frozen=True)
class ConsentStatus:
    """Whether a user gave every required consent at ``version``, and which types are ``missing``."""

    ok: bool
    version: str
    missing: tuple[str, ...]


def evaluate_consent_status(
    records: Iterable[ConsentRecord], *, document_version: str, now: datetime | None = None,
) -> ConsentStatus:
    """
    Judge one user's consent records, in any order.

    Of each required type only the latest record counts, and of two with the same time the revocation. It has to be
    a grant of ``document_version`` that has not expired; an older one never comes back.
    """
    now = now or datetime.now(UTC)
    latest: dict[ConsentType, ConsentRecord] = {}
    for record in records:
        known = latest.get(record.consent_type)
        if known is None or (record.granted_at, not record.granted) > (known.granted_at, not known.granted):
            latest[record.consent_type] = record

    def _is_given(consent_type: ConsentType) -> bool:
        record = latest.get(consent_type)
        return (record is not None and record.granted and record.version == document_version
                and (record.expires_at is None or record.expires_at > now))

    missing = tuple(consent_type.value for consent_type in REQUIRED_CONSENTS if not _is_given(consent_type))
    return ConsentStatus(ok=not missing, version=document_version, missing=missing)
