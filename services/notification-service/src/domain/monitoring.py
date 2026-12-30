"""
Solace-AI Notification Service - Risk monitoring digest (D-06, MVP-086, MVP-154, MVP-156) and the periodic sweeps.

An ELEVATED assessment pages nobody. It is added to the user's window in the store, and ``send_due`` mails one summary
per user and window. No event handler sends this mail, so a slow relay never holds up a crisis page. A summary that
nobody got is owed until somebody has it or the user is erased, however long the relay is away (WS-13.F7).

Logs carry counts, roles and error types; never an address, a user id or event text.

Architecture Layer: Domain
"""
from __future__ import annotations

import asyncio
import contextlib
import time
from collections.abc import Awaitable, Callable, Sequence
from datetime import UTC, datetime, timedelta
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
# The pause before the next try grows to this. Under the 65 minutes for which MonitoringAlertDeliveryFailed lasts after a
# failure, so the alert does not end while a summary is still owed.
RISK_DIGEST_MAX_PAUSE_SECONDS = 3600
# From this failed attempt on, about four hours after the first, the log is critical.
RISK_DIGEST_CRITICAL_ATTEMPTS = 10
# One sweep takes so many windows, those that waited longest for a try first.
RISK_DIGEST_BATCH = 50
_MAX_LISTED = 10_000
RISK_DELIVERY_TIMEOUT_SECONDS = 8.0
# How long a shutdown waits for the mails the sweeps have in hand; under the runtime's 5 s for one shutdown step.
SWEEP_STOP_SECONDS = 4.0

_CHANNEL = ChannelType.EMAIL


class _ErasedMeanwhile(Exception):  # noqa: N818 - an outcome, not an error
    """The user was erased after the sweep listed the window (D-24): nothing is owed, and nobody else is mailed."""


def _key(window: RiskWindow) -> tuple[UUID, datetime]:
    return window.user_id, window.window_started_at


def _told(window: RiskWindow) -> tuple[int, str, tuple[str, ...]]:
    """What the summary says. The second event of a turn can change it without a further assessment."""
    return window.assessment_count, window.max_level, tuple(window.categories)


def _pause(attempts: int) -> timedelta:
    """How long a window waits after ``attempts`` failed ones: the next sweep first, then twice as long every time."""
    sweeps = 2 ** min(max(attempts - 1, 0), 10) - 1
    return timedelta(seconds=min(sweeps * RISK_DIGEST_SWEEP_SECONDS, RISK_DIGEST_MAX_PAUSE_SECONDS))


class RiskDigest:
    """One ``RISK_ALERT`` mail per user and window: to the clinicians on call, else to the fallback mailbox.

    A clinician on call never gets the one about themselves (WS-13.F10).
    """

    def __init__(
        self,
        *,
        episodes: CrisisAlertRepository,
        deliveries: DeliveryRepository,
        roster: Roster,
        notifier: Notifier,
        settings: AlertSettings,
        clock: Callable[[], datetime] | None = None,
        monotonic: Callable[[], float] = time.monotonic,
    ) -> None:
        self._episodes = episodes
        self._deliveries = deliveries
        self._roster = roster
        self._notifier = notifier
        self._settings = settings
        self._clock = clock or (lambda: datetime.now(UTC))
        self._monotonic = monotonic
        # Per window that failed, when this process tried it last (monotonic). After a restart each one is tried at once.
        self._last_tried: dict[tuple[UUID, datetime], float] = {}
        # Per window whose summary arrived but which could not be marked as sent, what that summary said.
        self._mailed: dict[tuple[UUID, datetime], tuple[int, str, tuple[str, ...]]] = {}

    async def record(self, *, user_id: UUID, level: str, categories: Sequence[str], correlation_id: UUID) -> None:
        """Add one assessment to the user's window, once per ``correlation_id``. Never sends mail."""
        await self._episodes.record_risk(user_id=user_id, level=level, categories=categories, now=self._clock(),
                                         correlation_id=correlation_id)
        logger.info("risk_recorded", level=level, correlation_id=str(correlation_id))

    async def send_due(self, *, stopping: Callable[[], bool] = lambda: False) -> int:
        """Mail the summary of every window that is over; return how many reached someone.

        A window that reached nobody stays owed and is tried again, less and less often but at least every
        ``RISK_DIGEST_MAX_PAUSE_SECONDS``. One window's failure does not stop the next one, also when the store does not
        answer after the mail. A window that was mailed but not marked is only marked by the next sweep; a restart
        before that repeats the mail. A window that was erased after the listing is dropped, which is no failure. Once
        ``stopping()`` is true no other window is started.
        """
        windows = await self._due()
        if not windows:
            return 0
        clinicians = await self._on_call()
        delivered = 0
        for window in windows:
            if stopping():
                break
            if self._mailed.get(_key(window)) == _told(window):
                await self._mark_sent(window)
                continue
            self._last_tried[_key(window)] = self._monotonic()
            try:
                errors = await self._send(window, [c for c in clinicians if c.user_id != window.user_id])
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
            self._last_tried.pop(_key(window), None)
            self._mailed[_key(window)] = _told(window)
            await self._mark_sent(window)
        return delivered

    async def _mark_sent(self, window: RiskWindow) -> None:
        try:
            # With what was mailed: an event that changed it during the send keeps the window open for the next digest.
            await self._episodes.mark_risk_sent(
                window.user_id, now=self._clock(), assessment_count=window.assessment_count, max_level=window.max_level,
                categories=window.categories)
        except Exception as exc:
            logger.error("risk_window_not_marked", outcome="delivered", error_type=type(exc).__name__)
            return
        self._mailed.pop(_key(window), None)

    async def _due(self) -> list[RiskWindow]:
        """The windows whose turn it is. Those that still pause must not fill the limit, so it applies after them."""
        now = self._clock()
        owed = await self._episodes.due_risk_windows(
            now=now, window_seconds=self._settings.alert_coalesce_seconds, limit=_MAX_LISTED)
        listed = {_key(window) for window in owed}
        self._last_tried = {key: at for key, at in self._last_tried.items() if key in listed}
        self._mailed = {key: told for key, told in self._mailed.items() if key in listed}
        elapsed = self._monotonic()

        def waited(window: RiskWindow) -> float:
            tried = self._last_tried.get(_key(window))
            return (now - window.window_started_at).total_seconds() if tried is None else elapsed - tried

        due = [w for w in owed if _key(w) not in self._last_tried or waited(w) >= _pause(w.attempts).total_seconds()]
        due.sort(key=waited, reverse=True)
        return due[:RISK_DIGEST_BATCH]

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
        """One recorded attempt to one recipient. ``None`` when it was delivered, else an error type.

        A mail that arrived counts as delivered whatever happens to its record: nobody else needs it then.
        """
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
        except Exception as exc:
            logger.error("risk_alert_record_failed", recipient_role=recipient.role, error_type=type(exc).__name__)
        logger.info("risk_alert_attempt", recipient_role=recipient.role, error_type=result.error_message,
                    outcome="delivered" if result.success else "failed")
        return None if result.success else result.error_message or "Unknown"

    async def _failed(self, window: RiskWindow, errors: list[str]) -> None:
        MONITORING_ALERT_DELIVERY_TOTAL.labels(outcome="failed").inc()
        logger.error("risk_alert_delivery_failed", attempt=window.attempts + 1, error_types=sorted(set(errors)))
        try:
            after = await self._episodes.mark_risk_failed_attempt(window.user_id)
        except LookupError:  # the user was erased meanwhile (D-24): nothing is owed, and the next window must go on
            logger.info("risk_window_erased_during_send")
            return
        except Exception as exc:  # not counted, so its pause does not grow
            logger.error("risk_window_not_marked", outcome="failed", error_type=type(exc).__name__)
            return
        if after.attempts >= RISK_DIGEST_CRITICAL_ATTEMPTS:
            logger.critical("risk_alert_undeliverable", attempts=after.attempts, level=after.max_level,
                            assessments=after.assessment_count,
                            hint="nobody has this summary; it is owed and tried again, see risk_alert_windows")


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
