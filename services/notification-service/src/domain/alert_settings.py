"""
Solace-AI Notification Service - Crisis alert settings (IF-02).

Where the roster lives, who is paged when nobody else can be, how pages coalesce and repeat,
and the public base URL of the acknowledgement link. A strict boot refuses placeholders.
"""
from __future__ import annotations

import ipaddress
import re
from urllib.parse import urlsplit

import structlog
from pydantic import AliasChoices, Field
from pydantic_settings import BaseSettings, SettingsConfigDict

from solace_infrastructure.runtime import StartupDependencyError, is_strict_environment

from .channels import _validate_email_address

logger = structlog.get_logger(__name__)

# One plain ASCII address whose domain has at least one dot; no display name, list or whitespace.
_ADDRESS = re.compile(r"[A-Za-z0-9.!#$%&'*+/=?^_`{|}~-]+@(?:[A-Za-z0-9-]+\.)+[A-Za-z][A-Za-z0-9-]*")
_PLACEHOLDER_ADDRESS = "oncall@solace-ai.com"
# This host, the dev default @localhost.invalid, and example.com and the like. Other .invalid names pass: the strict
# E2E profile and the examples of the env contract use them.
_PLACEHOLDER_DOMAIN = re.compile(r"(.+\.)?localhost(\.invalid|\.localdomain)?|(.+\.)?example\.(?!invalid$)[a-z]+")


def address_problem(address: str) -> str | None:
    """Why ``address`` can be neither the sender nor the fallback mailbox, in fixed words; None when it can.

    What the email channel would refuse to mail is refused here, so a strict start cannot accept it.
    """
    if not address.strip():
        return "is not set"
    if not _ADDRESS.fullmatch(address) or not _validate_email_address(address):
        return "is not a single email address"
    if address.lower() == _PLACEHOLDER_ADDRESS or _PLACEHOLDER_DOMAIN.fullmatch(address.lower().rpartition("@")[2]):
        return "is a placeholder address"
    return None


def _url_problem(url: str) -> str | None:
    """Why ``url`` cannot be a base URL that another host uses, in fixed words; None when it can.

    ``http`` is allowed (the peer URL is on the internal network and the strict e2e stack uses it).
    """
    not_absolute = "is not an absolute http(s) URL"
    if not url.strip():
        return "is not set"
    if re.search(r"[\s\x00-\x1f\x7f]", url):  # urlsplit drops some of these silently
        return not_absolute
    try:
        parts = urlsplit(url)
        parts.port  # noqa: B018 - raises ValueError on a malformed port
    except ValueError:
        return not_absolute
    host = (parts.hostname or "").rstrip(".")
    if parts.scheme not in ("http", "https") or not host:
        return not_absolute
    if "@" in parts.netloc or "?" in url or "#" in url:
        return "must not carry credentials, a query or a fragment"
    if host == "localhost" or host.endswith(".localhost"):
        return "names localhost"
    try:
        address = ipaddress.ip_address(host)
    except ValueError:
        return None
    for candidate in (address, getattr(address, "ipv4_mapped", None)):
        if candidate is not None and (candidate.is_loopback or candidate.is_unspecified):
            return "names a loopback address"
    return None


class AlertSettings(BaseSettings):
    """Crisis alert configuration."""

    user_service_url: str = Field(
        default="http://localhost:8001",
        validation_alias=AliasChoices("SERVICE_USER_SERVICE_URL", "NOTIFICATION_USER_SERVICE_URL"),
        description="user-service base URL for the IF-08 roster (the second name is the legacy alias)",
    )
    fallback_oncall_email: str = Field(
        default="", description="Mailbox paged when no clinician can be reached",
    )
    alert_coalesce_seconds: int = Field(default=900, ge=60)
    repage_after_seconds: int = Field(default=900, ge=10)
    max_repages: int = Field(default=3, ge=0, le=10)
    ack_base_url: str = Field(
        default="http://localhost:8003", description="Public base URL of the acknowledgement link",
    )

    model_config = SettingsConfigDict(env_prefix="NOTIFICATION_", populate_by_name=True, extra="ignore")

    def validate_for(self, environment: str) -> None:
        """Refuse placeholder or partial alert settings in a strict environment; warn elsewhere.

        Strict means ``environment`` or the bare ``ENVIRONMENT`` is staging or production, so a
        lax service environment cannot switch the check off. Only variable names are reported.

        Raises:
            StartupDependencyError: a strict environment with an unusable setting.
        """
        checks = {
            "NOTIFICATION_FALLBACK_ONCALL_EMAIL": address_problem(self.fallback_oncall_email),
            "NOTIFICATION_ACK_BASE_URL": _url_problem(self.ack_base_url),
            "SERVICE_USER_SERVICE_URL": _url_problem(self.user_service_url),
        }
        problems = {name: problem for name, problem in checks.items() if problem}
        if not problems:
            return
        if is_strict_environment(environment) or is_strict_environment():
            raise StartupDependencyError(
                "notification_settings", "; ".join(f"{name} {problem}" for name, problem in problems.items())
            )
        logger.warning("alert_settings_incomplete", variables=list(problems))
