"""
Solace-AI Notification Service - Crisis alert recipients (IF-08).

Reads the on-call roster and a user's care team from user-service with a service token
(MVP-011, MVP-064). A lookup that fails raises ``RosterUnavailable``; it is never reported as
an empty roster, because "nobody is on call" and "we could not ask" need different pages.
"""
from __future__ import annotations

import asyncio
import hashlib
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass, field
from typing import Any, Literal
from uuid import UUID, uuid4

import httpx
import structlog
from pydantic import BaseModel, StrictBool

logger = structlog.get_logger(__name__)

# Bounds one whole lookup: token, connection, response and parsing.
ROSTER_LOOKUP_TIMEOUT_SECONDS = 3.0

_ON_CALL_ROUTE = "/api/v1/internal/clinicians/on-call"
_CARE_TEAM_ROUTE = "/api/v1/internal/users/{user_id}/care-team"
_USER_NOT_FOUND = "USER_NOT_FOUND"


class RosterUnavailable(Exception):  # noqa: N818 - public name fixed by the WS-13.5 interface
    """The roster could not be read. Carries only a status code or an exception class name."""


# Contact details and names stay out of every repr, so a logged or raised object cannot carry them.
@dataclass(frozen=True)
class Clinician:
    """A clinician who can be paged."""

    user_id: UUID
    display_name: str = field(repr=False)
    email: str | None = field(repr=False)
    phone_e164: str | None = field(repr=False)
    role: str
    is_backup: bool


@dataclass(frozen=True)
class CareTeam:
    """A user's assigned clinicians, plus the user's identity when they consented to share it.

    ``known`` is False when user-service has no such account (any more): then nobody refused anything.
    """

    user_id: UUID
    display_name: str | None = field(repr=False)
    contact_email: str | None = field(repr=False)
    contact_phone_e164: str | None = field(repr=False)
    crisis_contact_consent: bool
    clinicians: tuple[Clinician, ...]
    known: bool = True


@dataclass(frozen=True)
class AlertRecipient:
    """One address a page goes to, and why."""

    address: str = field(repr=False)
    role: Literal["care_team", "on_call", "backup", "fallback"]
    user_id: UUID | None = None
    phone_e164: str | None = field(default=None, repr=False)

    @property
    def hash(self) -> str:
        return recipient_hash(self.address)


def recipient_hash(address: str) -> str:
    """The sha256 hex digest stored in place of an address (case and outer whitespace ignored)."""
    return hashlib.sha256(address.strip().lower().encode()).hexdigest()


class _ClinicianBody(BaseModel):
    user_id: UUID
    display_name: str
    email: str | None
    phone_e164: str | None
    role: str
    is_backup: StrictBool

    def to_domain(self) -> Clinician:
        return Clinician(
            user_id=self.user_id,
            display_name=self.display_name,
            email=_blank_to_none(self.email),
            phone_e164=_blank_to_none(self.phone_e164),
            role=self.role,
            is_backup=self.is_backup,
        )


class _OnCallBody(BaseModel):
    clinicians: list[_ClinicianBody]


class _CareTeamBody(BaseModel):
    user_id: UUID
    display_name: str | None
    contact_email: str | None
    contact_phone_e164: str | None
    crisis_contact_consent: StrictBool
    clinicians: list[_ClinicianBody]


def _blank_to_none(value: str | None) -> str | None:
    return (value or "").strip() or None


def _names_unknown_user(response: httpx.Response) -> bool:
    """True when a 404 body says USER_NOT_FOUND: ``{code}``, ``{detail}`` or ``{detail: {code}}``.

    Any other 404 comes from a missing route or a wrong peer, which is a failed lookup.
    """
    try:
        body = response.json()
    except ValueError:
        return False
    if not isinstance(body, dict):
        return False
    detail = body.get("detail")
    nested = detail.get("code") if isinstance(detail, dict) else detail
    return _USER_NOT_FOUND in (body.get("code"), nested)


class RosterClient:
    """IF-08 client. ``headers`` returns the service-token headers for one request."""

    def __init__(
        self,
        base_url: str,
        *,
        headers: Callable[[], Awaitable[Mapping[str, str]]],
        timeout_seconds: float = ROSTER_LOOKUP_TIMEOUT_SECONDS,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self._base_url = base_url.rstrip("/")
        self._headers = headers
        self._timeout_seconds = timeout_seconds
        self._transport = transport

    async def on_call(self) -> list[Clinician]:
        """Every clinician on call, backups included.

        Raises:
            RosterUnavailable: the roster could not be read.
        """
        def parse(response: httpx.Response) -> list[Clinician]:
            return [c.to_domain() for c in _OnCallBody.model_validate(response.json()).clinicians]

        return await self._lookup(_ON_CALL_ROUTE, _ON_CALL_ROUTE, parse)

    async def care_team(self, user_id: UUID) -> CareTeam:
        """The user's care team; an unknown user has one with no clinicians and ``known`` False.

        Raises:
            RosterUnavailable: the care team could not be read.
        """
        def parse(response: httpx.Response) -> CareTeam:
            if response.status_code == 404:
                return CareTeam(user_id, None, None, None, False, (), known=False)
            body = _CareTeamBody.model_validate(response.json())
            if body.user_id != user_id:
                raise ValueError("the care team belongs to another user")
            consent = body.crisis_contact_consent
            return CareTeam(
                user_id=user_id,
                display_name=body.display_name if consent else None,
                contact_email=body.contact_email if consent else None,
                contact_phone_e164=body.contact_phone_e164 if consent else None,
                crisis_contact_consent=consent,
                clinicians=tuple(c.to_domain() for c in body.clinicians),
            )

        path = _CARE_TEAM_ROUTE.format(user_id=user_id)
        return await self._lookup(_CARE_TEAM_ROUTE, path, parse, accept=_names_unknown_user)

    async def _lookup(
        self,
        route: str,
        path: str,
        parse: Callable[[httpx.Response], Any],
        *,
        accept: Callable[[httpx.Response], bool] | None = None,
    ) -> Any:
        """GET ``path`` and parse a 2xx (or a 404 that ``accept`` takes); anything else raises.

        Only ``route`` (the template, without the user id) and an error type are logged. The
        cause is dropped from the traceback because a validation error quotes the body.
        """
        try:
            # httpx timeouts are per phase, so the total is bounded here.
            async with asyncio.timeout(self._timeout_seconds):
                headers = httpx.Headers(await self._headers())
                # A Kafka handler or a sweep has no request context to take these from.
                for name in ("X-Request-ID", "X-Correlation-ID"):
                    headers.setdefault(name, str(uuid4()))
                async with httpx.AsyncClient(timeout=self._timeout_seconds, transport=self._transport) as client:
                    response = await client.get(f"{self._base_url}{path}", headers=headers)
            if response.is_success or (response.status_code == 404 and accept is not None and accept(response)):
                return parse(response)
            reason = str(response.status_code)
        except Exception as exc:
            reason = type(exc).__name__
        logger.error("roster_lookup_failed", route=route, error_type=reason)
        raise RosterUnavailable(reason)
