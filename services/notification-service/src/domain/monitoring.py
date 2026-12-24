"""
Solace-AI Notification Service - Risk monitoring digest (D-06, MVP-086, MVP-154, MVP-156) and the periodic sweeps.

An ELEVATED assessment pages nobody. It is added to the user's window in the store, and ``send_due`` mails one summary
per user and window. No event handler sends this mail, so a slow relay never holds up a crisis page.

Logs carry counts, roles and error types; never an address, a user id or event text.

Architecture Layer: Domain
"""
from __future__ import annotations

import asyncio
import contextlib
import time
from collections.abc import Awaitable, Callable, Sequence
from datetime import UTC, datetime
from typing import TYPE_CHECKING
from uuid import UUID

import structlog

from .alert_metrics import MONITORING_ALERT_DELIVERY_TOTAL
from .alert_settings import AlertSettings
from .channels import ChannelType
from .crisis_paging import NOT_CLASSIFIED, Notifier, Roster, _once, _recipients, _utc_text
from .episodes import RiskWindow
from .recipients import AlertRecipient, RosterUnavailable
from .templates import RenderedTemplate, TemplateType

if TYPE_CHECKING:
    from ..infrastructure.crisis_alert_repository import CrisisAlertRepository
    from ..infrastructure.delivery_repository import DeliveryRepository

logger = structlog.get_logger(__name__)

RISK_DIGEST_SWEEP_SECONDS = 60
RISK_DIGEST_MAX_ATTEMPTS = 10
RISK_DELIVERY_TIMEOUT_SECONDS = 8.0
# How long a shutdown waits for the mails the sweeps have in hand; under the runtime's 5 s for one shutdown step.
SWEEP_STOP_SECONDS = 4.0

_CHANNEL = ChannelType.EMAIL


class _ErasedMeanwhile(Exception):  # noqa: N818 - an outcome, not an error
    """The user was erased after the sweep listed the window (D-24): nothing is owed, and nobody else is mailed."""


class RiskDigest:
    """One ``RISK_ALERT`` mail per user and window: to the clinicians on call, else to the fallback mailbox."""

    def __init__(
        self,
        *,
        episodes: CrisisAlertRepository,
        deliveries: DeliveryRepository,
        roster: Roster,
        notifier: Notifier,
        settings: AlertSettings,
        clock: Callable[[], datetime] | None = None,
    ) -> None:
        self._episodes = episodes
        self._deliveries = deliveries
        self._roster = roster
        self._notifier = notifier
        self._settings = settings
        self._clock = clock or (lambda: datetime.now(UTC))

    async def record(self, *, user_id: UUID, level: str, categories: Sequence[str], correlation_id: UUID) -> None:
        """Add one assessment to the user's window. Never sends mail."""
        await self._episodes.record_risk(user_id=user_id, level=level, categories=categories, now=self._clock())
        logger.info("risk_recorded", level=level, correlation_id=str(correlation_id))

    async def send_due(self, *, stopping: Callable[[], bool] = lambda: False) -> int:
        """Mail the summary of every window that is over; return how many reached someone.

        A window that reached nobody stays due until ``RISK_DIGEST_MAX_ATTEMPTS``. One window's failure does not stop
        the next one. A window that was erased after the listing is dropped, which is no failure. Once ``stopping()``
        is true no other window is started.
        """
        windows = await self._episodes.due_risk_windows(
            now=self._clock(), window_seconds=self._settings.alert_coalesce_seconds)
        if not windows:
            return 0
        clinicians = await self._on_call()
        delivered = 0
        for window in windows:
            if stopping():
                break
            try:
                errors = await self._send(window, clinicians)
            except _ErasedMeanwhile:
                logger.info("risk_window_erased_during_send")
                continue
            except Exception as exc:
                errors = [type(exc).__name__]
            if errors:
                await self._failed(window, errors)
                continue
            MONITORING_ALERT_DELIVERY_TOTAL.labels(outcome="delivered").inc()
            delivered += 1
            # With the count: an assessment that arrived during the send keeps the window open for the next digest.
            await self._episodes.mark_risk_sent(
                window.user_id, now=self._clock(), assessment_count=window.assessment_count)
        return delivered

    async def _on_call(self) -> list[AlertRecipient]:
        try:
            on_call = await self._roster.on_call()
        except RosterUnavailable:  # logged by the client
            return []
        return _once(_recipients((c for c in on_call if not c.is_backup), "on_call"))

    async def _send(self, window: RiskWindow, clinicians: list[AlertRecipient]) -> list[str]:
        """One pass: every clinician at once, then the fallback mailbox. Empty when someone has it, else the errors.

        ``_ErasedMeanwhile`` ends it before the next mail; only the mails already in hand can still go out.
        """
        rendered = self._notifier.render(TemplateType.RISK_ALERT, {
            "level": window.max_level,
            # The window holds codes only, so whether an indicator was withheld is unknown here.
            "categories": ", ".join(window.categories) or NOT_CLASSIFIED,
            "assessment_count": window.assessment_count,
            "window_start": _utc_text(window.window_started_at),
            "window_end": _utc_text(window.last_event_at),
            "user_id": str(window.user_id),
        })
        address = self._settings.fallback_oncall_email.strip()
        fallback = [AlertRecipient(address=address, role="fallback")] if address else []
        errors: list[str] = []
        for tier in (clinicians, _once(fallback, already=clinicians)):
            # Read again for every tier: the listing can be minutes old by now, and the tier before took its time.
            if not await self._episodes.has_risk_window(window.user_id, started_at=window.window_started_at):
                raise _ErasedMeanwhile
            results = await asyncio.gather(
                *(self._deliver(window, recipient, rendered) for recipient in tier), return_exceptions=True)
            if None in results:
                return []
            if any(isinstance(r, _ErasedMeanwhile) for r in results):
                raise _ErasedMeanwhile
            errors += [type(r).__name__ if isinstance(r, BaseException) else str(r) for r in results]
        return errors or ["NoRecipient"]

    async def _deliver(self, window: RiskWindow, recipient: AlertRecipient, rendered: RenderedTemplate) -> str | None:
        """One recorded attempt to one recipient. ``None`` when it was delivered, else an error type."""
        claim = await self._deliveries.claim(
            kind="risk_digest", channel=_CHANNEL.value, template_id=TemplateType.RISK_ALERT.value,
            recipient_hash=recipient.hash, recipient_role=recipient.role, subject_user_id=window.user_id,
            now=self._clock())
        started = time.monotonic()
        result = await self._notifier.deliver_one(
            _CHANNEL, recipient.address, rendered, timeout_seconds=RISK_DELIVERY_TIMEOUT_SECONDS)
        try:
            await self._deliveries.record_attempt(
                claim, delivered=result.success, error_code=result.error_message,
                duration_ms=int((time.monotonic() - started) * 1000), now=self._clock(),
                external_message_id=result.message_id)
        except LookupError:  # only the erasure removes a record; it does so before it deletes the window
            raise _ErasedMeanwhile from None
        logger.info("risk_alert_attempt", recipient_role=recipient.role, error_type=result.error_message,
                    outcome="delivered" if result.success else "failed")
        return None if result.success else result.error_message or "Unknown"

    async def _failed(self, window: RiskWindow, errors: list[str]) -> None:
        MONITORING_ALERT_DELIVERY_TOTAL.labels(outcome="failed").inc()
        logger.error("risk_alert_delivery_failed", attempt=window.attempts + 1, error_types=sorted(set(errors)))
        try:
            after = await self._episodes.mark_risk_failed_attempt(window.user_id, max_attempts=RISK_DIGEST_MAX_ATTEMPTS)
        except LookupError:  # the user was erased meanwhile (D-24): nothing is owed, and the next window must go on
            logger.info("risk_window_erased_during_send")
            return
        if after.status == "failed":
            logger.critical("risk_alert_undeliverable", attempts=after.attempts, level=after.max_level,
                            assessments=after.assessment_count,
                            hint="nobody has this summary; the user is in risk_alert_windows with status failed")


async def run_periodic(name: str, fn: Callable[[], Awaitable[int]], *, interval_seconds: float,
                       stop: asyncio.Event | None = None) -> None:
    """Run ``fn`` now and then ``interval_seconds`` after each run, until cancelled. A failed run is logged.

    When ``stop`` is set, the run in hand is the last one and the task ends.
    """
    stop = stop or asyncio.Event()
    while not stop.is_set():
        try:
            await fn()
        except Exception as exc:
            logger.error("periodic_task_failed", task=name, error_type=type(exc).__name__)
        with contextlib.suppress(TimeoutError):
            await asyncio.wait_for(stop.wait(), interval_seconds)
