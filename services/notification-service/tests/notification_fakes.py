"""Test doubles shared by the notification-service unit tests and tests/realinfra/notification-alert-delivery."""
from __future__ import annotations

import asyncio
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import Any
from uuid import UUID, uuid4

from src.domain.alert_settings import AlertSettings
from src.domain.channels import ChannelRegistry, ChannelType, DeliveryResult, SMSChannel, SMSConfig
from src.domain.crisis_paging import CrisisPager, CrisisSignal
from src.domain.recipients import CareTeam, Clinician, RosterUnavailable
from src.domain.templates import RenderedTemplate, TemplateRegistry, TemplateType
from src.infrastructure.crisis_alert_repository import InMemoryCrisisAlertRepository
from src.infrastructure.delivery_repository import InMemoryDeliveryRepository

START = datetime(2026, 10, 19, 8, 0, tzinfo=UTC)


class FixedClock:
    """A clock that moves only when the test says so: ``clock()`` reads it, ``advance(seconds)`` moves it.

    ``monotonic()`` moves with it. ``step(seconds)`` sets the wall clock alone, as an administrator or NTP does.
    """

    def __init__(self, start: datetime = START) -> None:
        self._now, self._elapsed = start, 1000.0

    def __call__(self) -> datetime:
        return self._now

    def advance(self, seconds: float) -> None:
        self.step(seconds)
        self._elapsed += seconds

    def step(self, seconds: float) -> None:
        self._now += timedelta(seconds=seconds)

    def monotonic(self) -> float:
        return self._elapsed


class FakeRoster:
    """The IF-08 roster. ``fail`` makes both lookups unavailable; ``fail_care_team`` and ``fail_on_call`` only one."""

    def __init__(self, *, on_call: Iterable[Clinician] = (), care_teams: Mapping[UUID, CareTeam] | None = None,
                 fail: bool = False, fail_care_team: bool = False, fail_on_call: bool = False) -> None:
        self.on_call_clinicians = list(on_call)
        self.care_teams = dict(care_teams or {})
        self.fail_care_team, self.fail_on_call = fail or fail_care_team, fail or fail_on_call

    async def on_call(self) -> list[Clinician]:
        if self.fail_on_call:
            raise RosterUnavailable("ConnectError")
        return list(self.on_call_clinicians)

    async def care_team(self, user_id: UUID) -> CareTeam:
        if self.fail_care_team:
            raise RosterUnavailable("ConnectError")
        return self.care_teams.get(user_id) or care_team(user_id)


@dataclass
class Sent:
    """One accepted message."""

    channel: str
    address: str
    subject: str
    body: str


class FakeNotifier:
    """Renders the real templates. ``reject`` addresses fail at once, ``hang`` addresses use up the whole timeout.

    ``sms_enabled`` registers an SMS channel; the text of a crisis SMS then comes from the real formatter.
    """

    def __init__(self, *, reject: Iterable[str] = (), hang: Iterable[str] = (), sms_enabled: bool = False) -> None:
        self.reject, self.hang = set(reject), set(hang)
        self.sent: list[Sent] = []
        self.attempts: list[str] = []
        self._templates = TemplateRegistry()
        self._channels = ChannelRegistry()
        if sms_enabled:
            self._channels.register_channel(SMSChannel(SMSConfig()))

    @property
    def channel_registry(self) -> ChannelRegistry:
        return self._channels

    def render(self, template_type: TemplateType, variables: Mapping[str, Any]) -> RenderedTemplate:
        return self._templates.render_template(template_type, dict(variables))

    async def deliver_one(self, channel_type: ChannelType, target: str, rendered: RenderedTemplate, *,
                          timeout_seconds: float, metadata: Mapping[str, Any] | None = None) -> DeliveryResult:
        self.attempts.append(target)
        error = None
        if target in self.hang:
            try:
                await asyncio.wait_for(asyncio.sleep(60), timeout_seconds)
            except TimeoutError:
                error = "TimeoutError"
        elif target in self.reject:
            error = "SMTPRecipientsRefused"
        else:
            body = rendered.body
            if channel_type is ChannelType.SMS and (metadata or {}).get("template_type") == "crisis_alert":
                body = SMSChannel._format_crisis_sms(dict(metadata))
            self.sent.append(Sent(channel_type.value, target, rendered.subject, body))
        return DeliveryResult(channel_type=channel_type, recipient=target, success=error is None, error_message=error)

    def to(self, address: str) -> list[Sent]:
        return [message for message in self.sent if message.address == address]


def clinician(email: str | None, *, backup: bool = False, phone: str | None = None) -> Clinician:
    return Clinician(user_id=uuid4(), display_name="Test Clinician", email=email, phone_e164=phone, role="clinician",
                     is_backup=backup)


def care_team(user: UUID, *members: Clinician, consent: bool = False, name: str | None = None,
              email: str | None = None, phone: str | None = None) -> CareTeam:
    return CareTeam(user_id=user, display_name=name, contact_email=email, contact_phone_e164=phone,
                    crisis_contact_consent=consent, clinicians=members)


def crisis_signal(user: UUID, level: str = "CRITICAL", turn: UUID | None = None, *, source: str = "safety-service",
                  categories: Iterable[str] = ("suicidal_ideation",), at: datetime | None = None,
                  indicators_dropped: bool = False) -> CrisisSignal:
    return CrisisSignal(user_id=user, level=level, correlation_id=turn or uuid4(), source=source,
                        categories=tuple(categories), detected_at=at or START, event_id=uuid4(),
                        indicators_dropped=indicators_dropped)


def make_pager(*, roster: Any, notifier: Any, clock: FixedClock, fallback: str = "fallback-oncall@test.invalid",
               window: int = 900) -> tuple[CrisisPager, InMemoryCrisisAlertRepository, InMemoryDeliveryRepository]:
    episodes, deliveries = InMemoryCrisisAlertRepository(), InMemoryDeliveryRepository()
    settings = AlertSettings(user_service_url="http://user-service:8001", ack_base_url="https://api.example.test",
                             fallback_oncall_email=fallback, alert_coalesce_seconds=window, repage_after_seconds=900,
                             max_repages=3)
    pager = CrisisPager(episodes=episodes, deliveries=deliveries, roster=roster, notifier=notifier, settings=settings,
                        clock=clock, monotonic=clock.monotonic)
    return pager, episodes, deliveries
