"""
Solace-AI Notification Service - Crisis paging (IF-09, MVP-011, MVP-064, MVP-082, MVP-151, MVP-299).

One detection becomes one decision about an episode (``decide_episode``), and a decision that requests a page is
delivered once inline: care team, then the on-call clinicians and the fallback mailbox, one bounded attempt each. A
page that reached no clinician stays pending in the store and is retried by ``retry_pending_pages``, so an unreachable
clinician never holds up the event consumer. An update about an acknowledged episode is retried the same way: it is
owed until a clinician has it. A page that nobody acknowledged goes to the backups and the fallback mailbox again
(``repage_due``, a few times); a re-page that reached nobody waits for the sweep too, which then sends it to them and
to the clinicians of an ordinary page. Nobody is paged about themselves: ``_look_up`` leaves the patient out of every
tier, and an empty tier passes the page on at once (WS-13.F10). The worst case of ``handle_detection`` is one roster
lookup and two tiers, about 20 s, or 22 s when the audit trail hangs; the consumer cancels a handler after 30 s.

With an SMS channel, the mail of a CRITICAL page has an SMS beside it (MVP-152). Only the mail decides whether a
clinician has the page, because the link is only there. The SMS starts with its mail and has the same time limit, but it
is a task of its own that no pass waits for: a provider that hangs holds up no recipient, no other patient's detection
and no slot of a sweep. ``end_texts`` ends the ones in hand on shutdown.

Logs name the alert reference, the recipient role and error types; never an address, a phone number, a user id or
event text. Every attempt to deliver a page leaves one audit row (IF-14), which also names the alert and the patient
by id. An audit that fails or hangs never stops a page, and all the waits for it share one small budget.

Architecture Layer: Domain
"""
from __future__ import annotations

import asyncio
import time
from collections.abc import Callable, Coroutine, Iterable, Mapping
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from functools import partial
from typing import TYPE_CHECKING, Any, Protocol
from uuid import UUID

import structlog

from solace_clinical import CATEGORIES, level_rank, parse_escalation_reason
from solace_common.enums import CrisisLevel
from solace_security.audit import AuditEventType, AuditOutcome
from solace_security.audit_runtime import audit, bounded

from .ack_pages import sign_in_url
from .alert_metrics import CRISIS_ALERT_DELIVERY_TOTAL, CRISIS_ALERT_LATENCY_SECONDS, CRISIS_ALERTS_UNACKNOWLEDGED
from .alert_settings import AlertSettings
from .channels import ChannelRegistry, ChannelType, DeliveryResult, SMSChannel
from .episodes import CrisisEpisode, EpisodeAction, decide_episode
from .recipients import AlertRecipient, CareTeam, Clinician, RosterUnavailable
from .templates import RenderedTemplate, TemplateType, _one_line

if TYPE_CHECKING:
    from solace_events.schemas import (
        BaseEvent,
        CrisisDetectedEvent,
        EscalationTriggeredEvent,
        SafetyAssessmentEvent,
    )

    from ..infrastructure.crisis_alert_repository import CrisisAlertRepository
    from ..infrastructure.delivery_repository import DeliveryRepository

logger = structlog.get_logger(__name__)

CRISIS_DELIVERY_TIMEOUT_SECONDS = 8.0
CRISIS_PAGE_RETRY_SWEEP_SECONDS = 15
# A pending page or an owed update is tried in every sweep at first, then less often but for as long as it is waiting.
# The slow interval stays under the 5 minute window of the CrisisAlertDeliveryFailed rule, so the alert keeps firing.
FAST_RETRY_PERIOD_SECONDS = 300
SLOW_RETRY_INTERVAL_SECONDS = 180
MAX_CONCURRENT_RETRIES = 4
COUNT_TIMEOUT_SECONDS = 5.0
# All waits for audit rows together may hold up the pages for one second in every fifteen. A limit for each page alone
# would add up over a sweep or a burst of detections. After that a row is written by its own task and nobody waits.
AUDIT_WAIT_SECONDS = 1.0
AUDIT_WAIT_WINDOW_SECONDS = 15.0
# How long a shutdown waits for the SMS in hand; under the runtime's 5 s for one shutdown step.
SMS_STOP_SECONDS = 4.0
# How often one clinician can get the SMS of one page while its mail keeps failing. An attempt counts unless the provider
# certainly did not take it: after a late or lost answer nobody knows, and an SMS every 15 s gets the number muted.
# The last one waits for SLOW_RETRY_INTERVAL_SECONDS, so a short outage of the provider cannot use up all of them.
MAX_POSSIBLE_TEXTS = 3
_NOT_TAKEN = frozenset({"ConnectError", "ConnectTimeout", "PoolTimeout", "ProxyError", "HTTPStatusError",
                        "SMSContentRefused", "ChannelNotConfigured", "ChannelUnavailable"})
_MAX_LISTED = 10_000
ACK_TOKEN_TTL_SECONDS = 86_400
ACK_PATH = "/api/v1/notifications/crisis-alerts/ack/"
# Used and expired links are kept this long. The re-pager deletes them in steps: one an hour, or one in every sweep while
# a step was full.
ACK_LINK_KEPT = timedelta(days=7)
ACK_LINK_PURGE_BATCH = 500
ACK_LINK_PURGE_SECONDS = 3600

NOT_CLASSIFIED = "not classified (open the patient record)"
ACCOUNT_CLOSED = "The account was closed or is not found. An earlier page with this ref may hold the contact details"

_CHANNEL = ChannelType.EMAIL
_UPDATE = 0  # stands for the update mail among the page numbers, which start at 1
_REPAGE = -1  # reserves an episode for a re-page, whose page number is known only after the claim
_NEVER = datetime.min.replace(tzinfo=UTC)
# The patient chose these values; each one is cut on its own, so a long name never costs the clinician the contact.
_NAME_LENGTH, _EMAIL_LENGTH, _PHONE_LENGTH = 80, 254, 32


@dataclass(frozen=True)
class CrisisSignal:
    """One HIGH or CRITICAL detection, reduced to ids, codes and times.

    ``indicators_dropped`` is true when the producer sent something that is not a category code. It may be message
    text, so it is only counted.
    """

    user_id: UUID
    level: str
    correlation_id: UUID
    source: str
    categories: tuple[str, ...]
    detected_at: datetime
    event_id: UUID
    indicators_dropped: bool = False

    @classmethod
    def from_crisis_event(cls, event: CrisisDetectedEvent) -> CrisisSignal | None:
        """``None`` below HIGH."""
        return cls._from_event(event, event.crisis_level, event.trigger_indicators)

    @classmethod
    def from_escalation_event(cls, event: EscalationTriggeredEvent) -> CrisisSignal | None:
        """``None`` below HIGH. A reason that is not in the IF-06 format is free text and counts as dropped."""
        parsed = parse_escalation_reason(event.escalation_reason)
        if parsed is not None:
            return cls._from_event(event, event.priority, parsed[2])
        return cls._from_event(event, event.priority, (), dropped=int(bool(event.escalation_reason.strip())))

    @classmethod
    def from_assessment_event(cls, event: SafetyAssessmentEvent) -> CrisisSignal | None:
        """``None`` below HIGH."""
        return cls._from_event(event, event.risk_level, [factor.evidence for factor in event.risk_factors])

    @classmethod
    def _from_event(cls, event: BaseEvent, raw_level: str, indicators: Iterable[str], *,
                    dropped: int = 0) -> CrisisSignal | None:
        level = CrisisLevel.from_string(raw_level)
        if level_rank(level) < level_rank(CrisisLevel.HIGH):
            return None
        values = list(indicators)
        dropped += sum(value not in CATEGORIES for value in values)
        if dropped:
            logger.info("crisis_indicators_dropped", dropped_indicators=dropped)
        detected_at = event.metadata.timestamp
        return cls(
            user_id=event.user_id, level=level.value, correlation_id=event.metadata.correlation_id,
            source=event.metadata.source_service, categories=tuple(sorted(CATEGORIES.intersection(values))),
            detected_at=detected_at if detected_at.tzinfo else detected_at.replace(tzinfo=UTC),
            event_id=event.metadata.event_id, indicators_dropped=dropped > 0)


@dataclass(frozen=True)
class PageOutcome:
    """What one detection led to. Both counts are empty for a detection that sent nothing."""

    alert_id: UUID
    action: EpisodeAction
    clinician_deliveries: int
    fallback_delivered: bool


class Roster(Protocol):
    """The part of ``RosterClient`` the pager uses."""

    async def on_call(self) -> list[Clinician]: ...

    async def care_team(self, user_id: UUID) -> CareTeam: ...


class Notifier(Protocol):
    """The part of ``NotificationService`` the pager uses."""

    @property
    def channel_registry(self) -> ChannelRegistry: ...

    def render(self, template_type: TemplateType, variables: Mapping[str, Any]) -> RenderedTemplate: ...

    async def deliver_one(self, channel_type: ChannelType, target: str, rendered: RenderedTemplate, *,
                          timeout_seconds: float, metadata: Mapping[str, Any] | None = None) -> DeliveryResult: ...


@dataclass(frozen=True)
class _People:
    """The roster at the start of a pass. ``team`` is ``None`` when its lookup failed."""

    team: CareTeam | None
    care_team: list[AlertRecipient]
    on_call: list[AlertRecipient]
    backups: list[AlertRecipient]
    errors: list[Exception]

    @property
    def primary(self) -> list[AlertRecipient]:
        return self.care_team or self.on_call

    def named(self, user_id: UUID | None) -> list[AlertRecipient]:
        everyone = [*self.care_team, *self.on_call, *self.backups]
        return [r for r in everyone if user_id is not None and r.user_id == user_id][:1]


@dataclass(frozen=True)
class _Mail:
    """One message for several recipients. ``page_seq`` is ``None`` for an update, which has no link.

    Only the backups and the fallback mailbox see ``page_note``; for the others a re-page is an ordinary page.
    """

    episode: CrisisEpisode
    page_seq: int | None
    variables: Mapping[str, str] = field(repr=False)  # may hold the patient's name
    page_note: str = ""


@dataclass
class _Result:
    """``errors`` are the unexpected ones; a failed delivery is not an error. ``reached`` holds recipient hashes."""

    clinicians: int = 0
    fallback: bool = False
    reached: set[str] = field(default_factory=set)
    errors: list[Exception] = field(default_factory=list)


class CrisisPager:
    """Turns detections into episodes and pages, retries what reached no clinician and re-pages what nobody acknowledged.

    The delivery records make a retry skip who already has the page, but they are not a lock, so ``_in_flight`` keeps
    two passes of this process off the same page. Across replicas a page can be sent twice; it is never lost. Updates
    have no such record per recipient; ``_updated`` remembers it here, and a restart can repeat one mail.

    ``_texts`` holds the SMS in hand, so no pass starts a second one beside it, and ``_maybe_texted`` has the times of
    the ones that the provider took or may have taken (``MAX_POSSIBLE_TEXTS``). A restart forgets them too.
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
        self._in_flight: set[tuple[UUID, int]] = set()
        self._last_tried: dict[tuple[UUID, int], float] = {}  # monotonic: a set clock must not hold up a page (WS-13.F8)
        self._fast_until: dict[tuple[UUID, int], float] = {}  # monotonic, from the first try of this process
        # Per episode, when each recipient hash got an update, and the time of the acknowledgement that it was sent for
        self._updated: dict[UUID, dict[tuple[str, datetime | None], datetime]] = {}
        # Both per episode, page and recipient hash
        self._texts: dict[tuple[UUID, int, str], asyncio.Task[None]] = {}
        self._maybe_texted: dict[tuple[UUID, int, str], list[float]] = {}  # monotonic, as _last_tried
        self._audit_window_start = float("-inf")  # monotonic
        self._audit_waited = 0.0  # seconds in this window, by every sweep and detection together
        self._purge_links_at = float("-inf")  # monotonic

    @property
    def settings(self) -> AlertSettings:
        return self._settings

    async def handle_detection(self, signal: CrisisSignal) -> PageOutcome:
        """Store the decision about ``signal`` and send what it asks for, once.

        A failed delivery is an outcome, not an error: the page or update is left to the sweep. Unexpected errors are
        raised after every recipient was tried. A second run for the same event is a duplicate and sends nothing.
        """
        reserved: tuple[UUID, int] | None = None
        try:
            async with self._episodes.transaction() as tx:
                await self._episodes.lock_user(tx, signal.user_id)
                known = await self._episodes.find_by_correlation(tx, signal.user_id, signal.correlation_id)
                latest = await self._episodes.latest_for_user(tx, signal.user_id)
                now = self._clock()
                action, episode = decide_episode(
                    latest, signal, now=now, window_seconds=self._settings.alert_coalesce_seconds,
                    max_repages=self._settings.max_repages, duplicate_of=known)
                # Reserved before the commit makes the page visible to the sweep.
                if action in (EpisodeAction.OPEN, EpisodeAction.ESCALATE):
                    reserved = (episode.alert_id, episode.pages_requested)
                elif (action is EpisodeAction.UPDATE and (episode.alert_id, _UPDATE) not in self._in_flight
                        and not self._covered(episode, episode.last_update_sent_at)):
                    reserved = (episode.alert_id, _UPDATE)
                if reserved is not None:
                    self._in_flight.add(reserved)
                await (self._episodes.insert if action is EpisodeAction.OPEN else self._episodes.save)(tx, episode)
            logger.info("crisis_detection_handled", alert_ref=episode.ref, action=action.value,
                        event_id=str(signal.event_id))
            if reserved is None:
                return PageOutcome(episode.alert_id, action, 0, False)
            if action is EpisodeAction.UPDATE:
                result = await self._deliver_update(episode)
            else:
                result = await self._deliver_page(episode)
        finally:
            if reserved is not None:
                self._in_flight.discard(reserved)
        if result.errors:
            raise result.errors[0]
        return PageOutcome(episode.alert_id, action, result.clinicians, result.fallback)

    async def retry_pending_pages(self, *, stopping: Callable[[], bool] = lambda: False) -> int:
        """Give every pending page and owed update that is due one more pass; return how many reached a clinician.

        Pages go first: an update is about a crisis that a clinician has already taken over. A page that fails while
        this runs waits for the next sweep, so no update starts after ``CRISIS_PAGE_RETRY_SWEEP_SECONDS`` of updates;
        the next sweep goes on with the ones that waited longest. Once ``stopping()`` is true nothing
        else is started, so a shutdown cuts off no mail that could have waited. Never raises.
        """
        waiting: dict[tuple[UUID, int], CrisisEpisode] = {}
        complete = True
        for listing in (self._pending_pages, self._owed_updates):
            try:
                waiting.update(await listing())
            except Exception as exc:
                complete = False
                logger.error("crisis_page_sweep_failed", error_type=type(exc).__name__)
        if complete:
            self._last_tried = {key: at for key, at in self._last_tried.items() if key in waiting}
            self._fast_until = {key: at for key, at in self._fast_until.items() if key in waiting or key in self._in_flight}
            alive = {alert_id for alert_id, _ in (*waiting, *self._in_flight)}
            self._updated = {alert_id: sent for alert_id, sent in self._updated.items() if alert_id in alive}
            self._maybe_texted = {key: times for key, times in self._maybe_texted.items() if key[0] in alive}
        now = self._clock()
        due = [key for key, episode in waiting.items() if self._retry_due(key, episode, now)]
        due.sort(key=lambda key: self._last_tried.get(key, float("-inf")))
        slots = asyncio.Semaphore(MAX_CONCURRENT_RETRIES)
        pages = await asyncio.gather(*(
            self._retry(key, waiting[key].ref, slots, stopping) for key in due if key[1] != _UPDATE))
        stop_at = time.monotonic() + CRISIS_PAGE_RETRY_SWEEP_SECONDS
        updates = await asyncio.gather(*(
            self._retry(key, waiting[key].ref, slots, stopping, stop_at=stop_at) for key in due if key[1] == _UPDATE))
        return sum(pages) + sum(updates)

    async def repage_due(self, *, stopping: Callable[[], bool] = lambda: False) -> int:
        """Page the backups and the fallback mailbox about every episode that is still not acknowledged.

        Return how many re-pages reached somebody. One that did not stays pending for ``retry_pending_pages``.
        Once ``stopping()`` is true no other episode is claimed. Ends with a new count of the open episodes, and deletes
        old links after that. Never raises.
        """
        due: list[CrisisEpisode] = []
        try:
            due = await self._episodes.due_for_repage(
                now=self._clock(), after_seconds=self._settings.repage_after_seconds, max_repages=self._settings.max_repages)
        except Exception as exc:
            logger.error("crisis_repage_sweep_failed", error_type=type(exc).__name__)
        slots = asyncio.Semaphore(MAX_CONCURRENT_RETRIES)
        sent = await asyncio.gather(*(self._repage(e.alert_id, e.ref, slots, stopping) for e in due))
        await self.count_unacknowledged()
        if not stopping():
            await self._purge_links()
        return sum(sent)

    async def _purge_links(self) -> None:
        """One step of deleting the links that ended ``ACK_LINK_KEPT`` ago, when it is due. Never raises."""
        if self._monotonic() < self._purge_links_at:
            return
        deleted = 0
        try:
            async with asyncio.timeout(COUNT_TIMEOUT_SECONDS):
                deleted = await self._episodes.purge_ack_tokens(
                    ended_before=self._clock() - ACK_LINK_KEPT, limit=ACK_LINK_PURGE_BATCH)
        except Exception as exc:
            logger.warning("crisis_link_purge_failed", error_type=type(exc).__name__)
        if deleted < ACK_LINK_PURGE_BATCH:
            self._purge_links_at = self._monotonic() + ACK_LINK_PURGE_SECONDS

    async def end_texts(self) -> None:
        """For the shutdown, after the last pass: wait ``SMS_STOP_SECONDS`` for the SMS in hand, then cancel the rest."""
        texts = list(self._texts.values())
        if not texts:
            return
        _, unfinished = await asyncio.wait(texts, timeout=SMS_STOP_SECONDS)
        for text in unfinished:
            text.cancel()
        await asyncio.gather(*texts, return_exceptions=True)
        if unfinished:
            logger.warning("crisis_sms_cut_off", count=len(unfinished))

    async def count_unacknowledged(self) -> None:
        """Set the gauge from the store. Never raises.

        When the store does not answer the value is not a number. 0 would say that nobody waits; without a number the
        alert rule keeps its last state.
        """
        try:
            async with asyncio.timeout(COUNT_TIMEOUT_SECONDS):
                count: float = await self._episodes.count_open()
        except Exception as exc:
            count = float("nan")
            logger.error("crisis_unacknowledged_count_failed", error_type=type(exc).__name__)
        CRISIS_ALERTS_UNACKNOWLEDGED.set(count)

    async def _repage(self, alert_id: UUID, alert_ref: str, slots: asyncio.Semaphore,
                      stopping: Callable[[], bool]) -> bool:
        """Claim and send one re-page if it is still due when its turn comes. True: somebody has it."""
        async with slots:
            if stopping() or self._busy(alert_id):
                return False
            # Reserved before the claim makes the page visible to the other sweep, which would send it to the primary
            # tier. Its own key: a rise meanwhile reserves a page number, and each frees only what it reserved.
            key = (alert_id, _REPAGE)
            self._in_flight.add(key)
            try:
                # The listing can be minutes old by now. The claim checks the status and the re-page count, but a rise
                # and a late delivery restart the clock without changing either.
                episode, now = await self._episodes.get(alert_id), self._clock()
                wait = timedelta(seconds=self._settings.repage_after_seconds)
                if episode is None or now - (episode.last_paged_at or episode.opened_at) < wait:
                    return False
                claimed = await self._episodes.claim_repage(
                    alert_id, expected_repage_count=episode.repage_count, now=now)
                if claimed is None:  # acknowledged, resolved or claimed by another replica
                    return False
                result = await self._deliver_repage(claimed)
                for error in result.errors:
                    self._log_repage_error(alert_ref, error)
                return result.clinicians > 0 or result.fallback
            except Exception as exc:
                _count_failed()  # as in _retry
                self._log_repage_error(alert_ref, exc)
                return False
            finally:
                self._in_flight.discard(key)

    @staticmethod
    def _log_repage_error(alert_ref: str, error: Exception) -> None:
        logger.error("crisis_repage_failed", alert_ref=alert_ref, error_type=type(error).__name__)

    def _busy(self, alert_id: UUID) -> bool:
        """True while this process is sending anything about the episode."""
        return any(in_flight == alert_id for in_flight, _ in self._in_flight)

    async def _pending_pages(self) -> dict[tuple[UUID, int], CrisisEpisode]:
        pending = await self._episodes.pending_pages(limit=_MAX_LISTED)
        return {(e.alert_id, e.pages_requested): e for e in pending if not _taken_over(e)}

    async def _owed_updates(self) -> dict[tuple[UUID, int], CrisisEpisode]:
        owed = await self._episodes.owed_updates(window_seconds=self._settings.alert_coalesce_seconds, limit=_MAX_LISTED)
        return {(e.alert_id, _UPDATE): e for e in owed}

    def _update_owed(self, episode: CrisisEpisode) -> bool:
        """True when a detection after the acknowledgement asked for an update that no clinician got."""
        return (episode.status == "acknowledged" and episode.last_event_at > (episode.acknowledged_at or _NEVER)
                and not self._covered(episode, episode.last_update_sent_at))

    def _covered(self, episode: CrisisEpisode, sent_at: datetime | None) -> bool:
        """True when an update sent at ``sent_at`` also stands for the latest detection: one per window (D-06).

        One from before the current acknowledgement does not: it went to who had the alert then.
        """
        window = timedelta(seconds=self._settings.alert_coalesce_seconds)
        return (sent_at is not None and sent_at > (episode.acknowledged_at or _NEVER)
                and episode.last_event_at - sent_at <= window)

    def _retry_due(self, key: tuple[UUID, int], episode: CrisisEpisode, now: datetime) -> bool:
        requested_at = episode.last_event_at if key[1] == _UPDATE else episode.last_paged_at or episode.opened_at
        elapsed = self._monotonic()
        # The stored time looks old when the clock was set forward, so this process also knows when it began.
        if (now - requested_at < timedelta(seconds=FAST_RETRY_PERIOD_SECONDS)
                or elapsed < self._fast_until.get(key, float("-inf"))):
            return True
        return elapsed - self._last_tried.get(key, float("-inf")) >= SLOW_RETRY_INTERVAL_SECONDS

    def _note_try(self, key: tuple[UUID, int], *, retry: bool) -> None:
        self._last_tried[key] = self._monotonic()
        if not retry:
            self._fast_until[key] = self._last_tried[key] + FAST_RETRY_PERIOD_SECONDS

    async def _retry(self, key: tuple[UUID, int], alert_ref: str, slots: asyncio.Semaphore,
                     stopping: Callable[[], bool], *, stop_at: float | None = None) -> bool:
        """One more pass, or none when its turn comes after ``stop_at`` (monotonic) or a stop. True: a clinician has it."""
        async with slots:
            if stopping() or (stop_at is not None and time.monotonic() >= stop_at):
                return False
            alert_id, number = key
            if self._busy(alert_id):
                return False
            self._in_flight.add(key)
            try:
                # The listing can be minutes old by now.
                episode = await self._episodes.get(alert_id)
                if episode is None:
                    return False
                if number == _UPDATE:
                    if not self._update_owed(episode):
                        return False
                    result = await self._deliver_update(episode, retry=True)
                else:
                    if (episode.status == "resolved" or episode.pages_requested != number
                            or episode.page_count >= episode.pages_requested or _taken_over(episode)):
                        return False
                    if episode.repage_count and episode.status == "open":
                        result = await self._deliver_repage(episode, retry=True)
                    else:
                        result = await self._deliver_page(episode, retry=True)
                for error in result.errors:
                    self._log_retry_error(alert_ref, error)
                return result.clinicians > 0
            except Exception as exc:
                # Nobody else sees that this pass broke off, so the counter has to raise the alert.
                _count_failed()
                self._log_retry_error(alert_ref, exc)
                return False
            finally:
                self._in_flight.discard(key)

    @staticmethod
    def _log_retry_error(alert_ref: str, error: Exception) -> None:
        logger.error("crisis_page_retry_failed", alert_ref=alert_ref, error_type=type(error).__name__)

    async def _deliver_page(self, episode: CrisisEpisode, *, retry: bool = False) -> _Result:
        """One pass of page ``pages_requested``: the primary tier, and when no clinician has it, everybody else."""
        self._note_try((episode.alert_id, episode.pages_requested), retry=retry)
        people = await self._look_up(episode.user_id)
        first = self._first_tier(episode, people)
        second = self._everybody_else(people.on_call, people.backups, first, retry=retry)
        mail = _Mail(episode, episode.pages_requested, _content(episode, people.team))
        result = await self._send_in_tiers(mail, first, second, people.errors)
        await self._settle_page(episode, result, reached=episode.pages_requested if result.clinicians else 0)
        return result

    @staticmethod
    def _first_tier(episode: CrisisEpisode, people: _People) -> list[AlertRecipient]:
        first = people.primary
        if episode.status == "open" and episode.acknowledged_at is not None:
            # A rise reopened it: also tell who had taken it over (crisis-review F9).
            first = [*first, *people.named(episode.acknowledged_by)]
            if episode.max_level == CrisisLevel.CRITICAL.value:
                first = [*first, *people.on_call]
        return _once(first)

    async def _deliver_repage(self, episode: CrisisEpisode, *, retry: bool = False) -> _Result:
        """One pass of a claimed re-page: every backup on call and the fallback mailbox at once.

        A backup completes it. The fallback mailbox alone completes it only when a clinician had the page that is
        repeated or has this one. Otherwise that page has reached no clinician yet, and only a pending page is retried.

        A retry follows a pass that reached nobody, perhaps in an outage that used up every re-page. It also goes to the
        primary tier, but they do not complete it: this can be the last mail to the backups and the fallback mailbox.
        """
        self._note_try((episode.alert_id, episode.pages_requested), retry=retry)
        people = await self._look_up(episode.user_id)
        fallback = self._fallback()
        mail = _Mail(episode, episode.pages_requested, _content(episode, people.team),
                     page_note=f" (re-page {episode.repage_count})")
        first = _once([*people.backups, *(self._first_tier(episode, people) if retry else ()), *fallback])
        second = _once(people.on_call, already=first) if retry else []
        result = await self._send_in_tiers(mail, first, second, people.errors)
        backup_has_it = any(backup.hash in result.reached for backup in people.backups)
        fallback_has_it = any(mailbox.hash in result.reached for mailbox in fallback)
        clinician_knows = result.clinicians > 0 or _clinician_had_the_page(episode)
        nobody_else_exists = not people.backups and not fallback
        if backup_has_it or (fallback_has_it and clinician_knows) or (nobody_else_exists and result.clinicians > 0):
            reached = episode.pages_requested
        else:
            # A primary clinician has the content now; the page stays pending for the backups and the mailbox.
            reached = episode.pages_requested - 1 if result.clinicians else 0
        await self._settle_page(episode, result, reached=reached)
        return result

    async def _settle_page(self, episode: CrisisEpisode, result: _Result, *, reached: int) -> None:
        """Close the pages up to ``reached``. A higher ``pages_requested`` stays pending for the sweep."""
        if reached < episode.pages_requested:
            logger.error("crisis_page_pending", alert_ref=episode.ref, page_seq=episode.pages_requested,
                         fallback_delivered=result.fallback)
        if reached <= episode.page_count:  # nothing new; closing it again would restart the re-page clock
            return
        now = self._clock()
        await self._episodes.mark_page_complete(episode.alert_id, page_seq=reached, paged_at=now)
        if reached == episode.pages_requested:
            self._last_tried.pop((episode.alert_id, episode.pages_requested), None)
        if episode.page_count == 0:
            detected_at = episode.first_detected_at or episode.opened_at
            CRISIS_ALERT_LATENCY_SECONDS.observe(max(0.0, (now - detected_at).total_seconds()))

    def _everybody_else(self, clinicians: Iterable[AlertRecipient], backups: list[AlertRecipient],
                        first: list[AlertRecipient], *, retry: bool) -> list[AlertRecipient]:
        """The second tier: ``clinicians`` that are not in ``first``, and the fallback mailbox.

        The backups join when no such clinician is left, or in a retry, after a pass that reached none of them. A third
        tier in the first pass would not fit into the consumer's time limit.
        """
        others = _once(clinicians, already=first)
        return _once([*others, *(backups if retry or not others else ()), *self._fallback()], already=first)

    async def _deliver_update(self, episode: CrisisEpisode, *, retry: bool = False) -> _Result:
        """Tell a clinician that the crisis goes on after the acknowledgement.

        Who acknowledged comes first, or the primary tier when that is unknown; when none of them gets it, everybody
        else. An update that reached no clinician is not marked as sent, so the sweep and the next detection try again.
        The same holds when somebody else acknowledged while it was on its way; who has it already does not get it twice.
        """
        self._note_try((episode.alert_id, _UPDATE), retry=retry)
        people = await self._look_up(episode.user_id)
        first = _once(people.named(episode.acknowledged_by) or people.primary)
        second = self._everybody_else([*people.primary, *people.on_call], people.backups, first, retry=retry)
        mail = _Mail(episode, None, _content(episode, people.team))
        result = await self._send_in_tiers(mail, first, second, people.errors)
        if not result.clinicians:
            logger.error("crisis_update_undelivered", alert_ref=episode.ref, fallback_delivered=result.fallback)
            return result
        marked = await self._episodes.mark_update_sent(
            episode.alert_id, now=self._clock(), acknowledged_at=episode.acknowledged_at,
            acknowledged_by=episode.acknowledged_by)
        self._last_tried.pop((episode.alert_id, _UPDATE), None)  # when it is still owed, the next sweep sends it
        if marked:
            self._updated.pop(episode.alert_id, None)
        return result

    async def _look_up(self, user_id: UUID) -> _People:
        """Who can be paged about ``user_id``, who is never one of them, on whatever list they stand (WS-13.F10)."""
        team, on_call = await asyncio.gather(
            self._roster.care_team(user_id), self._roster.on_call(), return_exceptions=True)
        errors = [e for e in (team, on_call) if isinstance(e, Exception) and not isinstance(e, RosterUnavailable)]
        team = None if isinstance(team, BaseException) else team
        on_call = [] if isinstance(on_call, BaseException) else _others(on_call, user_id)
        return _People(
            team=team,
            care_team=_recipients(_others(team.clinicians, user_id) if team else (), "care_team"),
            on_call=_recipients((c for c in on_call if not c.is_backup), "on_call"),
            backups=_recipients((c for c in on_call if c.is_backup), "backup"),
            errors=errors)

    def _fallback(self) -> list[AlertRecipient]:
        address = self._settings.fallback_oncall_email.strip()
        return [AlertRecipient(address=address, role="fallback")] if address else []

    async def _send_in_tiers(self, mail: _Mail, first: list[AlertRecipient], second: list[AlertRecipient],
                             errors: list[Exception]) -> _Result:
        """``first``, and ``second`` only when no clinician in ``first`` has the mail."""
        result = _Result(errors=errors)
        await self._send_to_all(mail, first, result)
        if not result.clinicians:
            await self._send_to_all(mail, second, result)
        if all(recipient.role == "fallback" for recipient in [*first, *second]):
            # Without a clinician to try nothing fails, so this keeps CrisisAlertDeliveryFailed firing.
            _count_failed()
        return result

    async def _send_to_all(self, mail: _Mail, recipients: list[AlertRecipient], result: _Result) -> None:
        """Send to every recipient at once and add up; one recipient's unexpected error does not stop the others.

        The SMS start at the same time, and nobody waits for them.
        """
        self._start_texts(mail, recipients)
        sent = await asyncio.gather(*(self._send(mail, recipient) for recipient in recipients), return_exceptions=True)
        for recipient, delivered in zip(recipients, sent, strict=True):
            if isinstance(delivered, Exception):
                result.errors.append(delivered)
            elif delivered is True:
                result.reached.add(recipient.hash)
                if recipient.role == "fallback":
                    result.fallback = True
                else:
                    result.clinicians += 1

    def _has_sms(self, mail: _Mail) -> bool:
        """CRITICAL pages and their re-pages, when an SMS channel is registered (D-12)."""
        return (mail.page_seq is not None and mail.episode.max_level == CrisisLevel.CRITICAL.value
                and self._notifier.channel_registry.get_channel(ChannelType.SMS) is not None)

    def _start_texts(self, mail: _Mail, recipients: list[AlertRecipient]) -> None:
        """The SMS of this page to everybody with a phone number, without the ones in hand or sent often enough."""
        if mail.page_seq is None or not self._has_sms(mail):
            return
        for recipient in recipients:
            key = (mail.episode.alert_id, mail.page_seq, recipient.hash)
            if recipient.phone_e164 and key not in self._texts and self._may_text(self._maybe_texted.get(key, [])):
                self._texts[key] = asyncio.create_task(self._send_sms(mail, recipient))
                self._texts[key].add_done_callback(partial(self._text_ended, key))

    def _may_text(self, times: list[float]) -> bool:
        """False when the provider may have taken enough SMS, or when the last one allowed has to wait."""
        if len(times) < MAX_POSSIBLE_TEXTS - 1:
            return True
        return len(times) < MAX_POSSIBLE_TEXTS and self._monotonic() - times[-1] >= SLOW_RETRY_INTERVAL_SECONDS

    def _text_ended(self, key: tuple[UUID, int, str], _task: asyncio.Task[None]) -> None:
        del self._texts[key]

    async def _send_sms(self, mail: _Mail, recipient: AlertRecipient) -> None:
        """The SMS beside one page mail. It never raises and its result goes to nobody (MVP-152).

        It cannot stand for the mail: the acknowledgement link is only there, and the provider's answer means "queued".
        """
        try:
            await self._send(mail, recipient, ChannelType.SMS)
        except Exception as exc:
            logger.error("crisis_sms_failed", alert_ref=mail.episode.ref, error_type=type(exc).__name__)

    async def _send(self, mail: _Mail, recipient: AlertRecipient, channel: ChannelType = _CHANNEL) -> bool:
        """One attempt to one recipient, or none when they already have this page or update. True: they have it."""
        episode, is_page = mail.episode, mail.page_seq is not None
        kind = "crisis_page" if is_page else "crisis_update"
        template = TemplateType.CRISIS_ALERT if is_page else TemplateType.CRISIS_UPDATE
        told = (recipient.hash, episode.acknowledged_at)
        if not is_page and self._covered(episode, self._updated.get(episode.alert_id, {}).get(told)):
            return True
        attempted, delivered, may_wait = True, False, True
        try:
            try:
                claim = await self._deliveries.claim(
                    kind=kind, channel=channel.value, template_id=template.value, alert_id=episode.alert_id,
                    page_seq=mail.page_seq, recipient_hash=recipient.hash, recipient_role=recipient.role,
                    subject_user_id=episode.user_id, now=self._clock())
                if claim.already_delivered:
                    attempted = False
                    return True
                if channel is ChannelType.SMS:
                    target, rendered, metadata = recipient.phone_e164 or "", *_sms(episode)
                else:
                    target, metadata = recipient.address, None
                    rendered = await self._render_mail(template, mail, recipient)
                started = time.monotonic()
                result = await self._notifier.deliver_one(
                    channel, target, rendered, timeout_seconds=CRISIS_DELIVERY_TIMEOUT_SECONDS, metadata=metadata)
            except Exception:
                _count_failed(channel)
                raise
            delivered = result.success
            duration_ms = int((time.monotonic() - started) * 1000)
            reached = "fallback_delivered" if recipient.role == "fallback" else "delivered"
            outcome = reached if delivered else "failed"
            CRISIS_ALERT_DELIVERY_TOTAL.labels(outcome=outcome, channel=channel.value).inc()
            logger.info(f"{kind}_attempt", alert_ref=episode.ref, page_seq=mail.page_seq, recipient_role=recipient.role,
                        channel=channel.value, outcome=outcome, error_type=result.error_message)
            if mail.page_seq is not None and channel is ChannelType.SMS and result.error_message not in _NOT_TAKEN:
                # Before the record: when that fails, this is all that keeps the sweeps from repeating the SMS.
                times = self._maybe_texted.setdefault((episode.alert_id, mail.page_seq, recipient.hash), [])
                times.append(self._monotonic())
                if not delivered and len(times) == MAX_POSSIBLE_TEXTS:
                    logger.warning("crisis_sms_not_repeated", alert_ref=episode.ref, page_seq=mail.page_seq)
            if delivered and not is_page:
                self._updated.setdefault(episode.alert_id, {})[told] = self._clock()
            await self._deliveries.record_attempt(
                claim, delivered=delivered, error_code=result.error_message, duration_ms=duration_ms,
                now=self._clock(), external_message_id=result.message_id)
            return delivered
        except asyncio.CancelledError:
            may_wait = False  # the consumer or a shutdown is waiting; the row is written by its own task
            raise
        finally:
            # After the record, which keeps a retry from sending the page twice.
            if mail.page_seq is not None and attempted:
                row = _audit_page(episode, mail.page_seq, recipient, channel, delivered=delivered)
                await self._write_audit_row(row, may_wait=may_wait)

    async def _render_mail(self, template: TemplateType, mail: _Mail, recipient: AlertRecipient) -> RenderedTemplate:
        variables = dict(mail.variables)
        if mail.page_seq is not None:
            variables["ack_url"] = await self._ack_url(mail.episode, recipient)
            variables["sign_in_url"] = sign_in_url(mail.episode.alert_id, base_url=self._settings.ack_base_url)
            if recipient.role in ("backup", "fallback"):
                variables["page_note"] = mail.page_note
        return self._notifier.render(template, variables)

    async def _write_audit_row(self, row: Coroutine[Any, Any, None], *, may_wait: bool) -> None:
        """Start ``row`` and wait for it as long as the shared budget of this window allows."""
        started = time.monotonic()
        if started - self._audit_window_start >= AUDIT_WAIT_WINDOW_SECONDS:
            self._audit_window_start, self._audit_waited = started, 0.0
        left = max(0.0, AUDIT_WAIT_SECONDS - self._audit_waited)
        try:
            await bounded(row, seconds=left if may_wait else 0.0)
        finally:
            self._audit_waited += time.monotonic() - started

    async def _ack_url(self, episode: CrisisEpisode, recipient: AlertRecipient) -> str:
        token = await self._episodes.issue_ack_token(
            episode.alert_id, recipient_hash=recipient.hash, now=self._clock(), ttl_seconds=ACK_TOKEN_TTL_SECONDS)
        return self._settings.ack_base_url.rstrip("/") + ACK_PATH + token


def _clinician_had_the_page(episode: CrisisEpisode) -> bool:
    """True when a clinician had the page that the re-pages repeat: the first one, or the one for the latest rise."""
    return episode.page_count >= episode.pages_requested - episode.repage_count


def _taken_over(episode: CrisisEpisode) -> bool:
    """True when it is acknowledged and only a re-page can still be pending: there is nobody left to wake up."""
    return episode.status == "acknowledged" and _clinician_had_the_page(episode)


def _sms(episode: CrisisEpisode) -> tuple[RenderedTemplate, dict[str, str]]:
    """The compact text and what the channel builds it from. Never the mail: that one can name the patient."""
    metadata = {"template_type": TemplateType.CRISIS_ALERT.value, "level": episode.max_level, "alert_ref": episode.ref}
    text = SMSChannel._format_crisis_sms(metadata)
    return RenderedTemplate(template_type=TemplateType.CRISIS_ALERT, subject="", body=text), metadata


async def _audit_page(episode: CrisisEpisode, page_seq: int, recipient: AlertRecipient, channel: ChannelType, *,
                      delivered: bool) -> None:
    """One row per attempt, ids and codes only: never the address, its hash or the link."""
    await audit(
        AuditEventType.CRISIS_ALERT_SENT if delivered else AuditEventType.CRISIS_ALERT_FAILED,
        actor_id="notification-service", actor_type="service", action="page",
        outcome=AuditOutcome.SUCCESS if delivered else AuditOutcome.FAILURE,
        resource_type="crisis_alert", resource_id=str(episode.alert_id), subject_user_id=str(episode.user_id),
        details={"channel": channel.value, "role": recipient.role, "level": episode.max_level, "attempt": page_seq})


def _count_failed(channel: ChannelType = _CHANNEL) -> None:
    CRISIS_ALERT_DELIVERY_TOTAL.labels(outcome="failed", channel=channel.value).inc()


def _others(clinicians: Iterable[Clinician], user_id: UUID) -> list[Clinician]:
    """``clinicians`` without the person that the alert is about."""
    return [c for c in clinicians if c.user_id != user_id]


def _recipients(clinicians: Iterable[Clinician], role: Any) -> list[AlertRecipient]:
    """The clinicians that have an address; the others cannot be paged and do not make a tier."""
    return [AlertRecipient(address=c.email, role=role, user_id=c.user_id, phone_e164=c.phone_e164)
            for c in clinicians if c.email]


def _once(recipients: Iterable[AlertRecipient], *, already: Iterable[AlertRecipient] = ()) -> list[AlertRecipient]:
    """``recipients`` with each address once, without those in ``already``."""
    seen, unique = {recipient.hash for recipient in already}, []
    for recipient in recipients:
        if recipient.hash not in seen:
            seen.add(recipient.hash)
            unique.append(recipient)
    return unique


def _content(episode: CrisisEpisode, team: CareTeam | None) -> dict[str, str]:
    """The lines a page and an update share."""
    if episode.first_detected_at is not None:
        detected_at = _utc_text(episode.first_detected_at)
    else:
        detected_at = f"{_utc_text(episode.opened_at)} (when the alert was opened; the detection time is unknown)"
    return {
        "level": episode.max_level,
        "categories": ", ".join(episode.categories) or NOT_CLASSIFIED,
        "sources": ", ".join(episode.sources),
        "detected_at": detected_at,
        "alert_id": str(episode.alert_id),
        "alert_ref": episode.ref,
        "patient_line": _patient_line(team),
        "page_note": "",
    }


def _patient_line(team: CareTeam | None) -> str:
    """The patient's identity, only with crisis-contact consent (D-12)."""
    if team is None:
        return "Patient identity unavailable (lookup failed)"
    if not team.known:
        return ACCOUNT_CLOSED
    if not team.crisis_contact_consent:
        return "Not shared (no crisis-contact consent)"
    parts = [_cut(team.display_name, _NAME_LENGTH), _cut(team.contact_email, _EMAIL_LENGTH),
             _cut(team.contact_phone_e164, _PHONE_LENGTH)]
    return ", ".join(part for part in parts if part) or "Shared, but no name or contact is on record"


def _cut(value: str | None, length: int) -> str:
    text = _one_line(value or "")
    return text if len(text) <= length else text[: length - 3] + "..."


def _utc_text(moment: datetime) -> str:
    return moment.astimezone(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
