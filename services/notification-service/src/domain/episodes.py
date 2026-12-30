"""
Solace-AI Notification Service - Crisis episodes, acknowledgement results and risk windows (MVP-082, IF-09).

Plain records of slot 015: ids, codes, times and counters only. A display name, an address or message text must never
be added to them. ``decide_episode`` holds the rules that turn detections into episodes and pages (MVP-299, D-06).

Architecture Layer: Domain
"""
from __future__ import annotations

import hashlib
from collections.abc import Iterable
from dataclasses import dataclass, field, replace
from datetime import datetime, timedelta
from enum import Enum
from typing import TYPE_CHECKING
from uuid import UUID, uuid4

from solace_clinical import level_rank

if TYPE_CHECKING:
    from .crisis_paging import CrisisSignal


@dataclass
class CrisisEpisode:
    """One crisis of one user. The field names are the ``crisis_alerts`` column names.

    ``first_detected_at`` is the detection time carried by the first event, ``None`` when it is unknown. ``opened_at``
    is when this service handled that event, which can be hours later after an outage. A page is pending while
    ``pages_requested > page_count``. ``last_paged_at`` is the re-page clock, not proof of a delivery: completing a page
    and requesting a further one both move it. ``acknowledged_by`` and ``acknowledged_at`` are history: after a rise
    reopened the episode they still name the last acknowledgement, so ask ``status``, never them, whether it is
    acknowledged.
    """

    alert_id: UUID
    user_id: UUID
    opened_at: datetime
    last_event_at: datetime
    max_level: str
    status: str = "open"
    correlation_ids: list[UUID] = field(default_factory=list)
    sources: list[str] = field(default_factory=list)
    categories: list[str] = field(default_factory=list)
    pages_requested: int = 0
    page_count: int = 0
    repage_count: int = 0
    last_paged_at: datetime | None = None
    acknowledged_by: UUID | None = None
    acknowledged_at: datetime | None = None
    resolved_by: UUID | None = None
    resolved_at: datetime | None = None
    last_update_sent_at: datetime | None = None
    first_detected_at: datetime | None = None

    @property
    def ref(self) -> str:
        """The short reference shown to clinicians."""
        return str(self.alert_id)[:8]


class EpisodeAction(str, Enum):
    """What one detection does to the episodes of its user. Only ``OPEN`` and ``ESCALATE`` request a page."""

    OPEN = "open"
    ESCALATE = "escalate"
    FOLD = "fold"
    DUPLICATE = "duplicate"
    UPDATE = "update"


def _merged(known: list[str], new: Iterable[str]) -> list[str]:
    return sorted({*known, *new})


def decide_episode(
    latest: CrisisEpisode | None,
    signal: CrisisSignal,
    *,
    now: datetime,
    window_seconds: int,
    max_repages: int,
    duplicate_of: CrisisEpisode | None = None,
) -> tuple[EpisodeAction, CrisisEpisode]:
    """Decide what ``signal`` does and return the episode to store; the given episodes are not changed.

    ``latest`` is the user's latest episode and ``duplicate_of`` the one that already holds this turn. A level above
    the episode's ``max_level`` always requests a page: later for the same turn, on an open episode, and after an
    acknowledgement, which it reopens so that the new page is re-paged and can be acknowledged. A resolved episode is
    never paged again, so its rise goes to the open episode or a new one. The window slides with every detection;
    when nobody acknowledged and all re-pages are used up, a new detection therefore starts a new page.
    """
    rank, window = level_rank(signal.level), timedelta(seconds=window_seconds)

    def requested(episode: CrisisEpisode) -> tuple[EpisodeAction, CrisisEpisode]:
        return EpisodeAction.ESCALATE, replace(
            _joined(episode, signal, now), status="open", pages_requested=episode.pages_requested + 1, repage_count=0)

    if duplicate_of is not None:
        if rank <= level_rank(duplicate_of.max_level):
            return EpisodeAction.DUPLICATE, replace(
                duplicate_of, sources=_merged(duplicate_of.sources, [signal.source]),
                categories=_merged(duplicate_of.categories, signal.categories))
        if duplicate_of.status != "resolved":
            return requested(duplicate_of)
    if latest is None or latest.status == "resolved" or now - latest.last_event_at > window:
        return EpisodeAction.OPEN, CrisisEpisode(
            alert_id=uuid4(), user_id=signal.user_id, opened_at=now, last_event_at=now, max_level=signal.level,
            correlation_ids=[signal.correlation_id], sources=[signal.source], categories=_merged([], signal.categories),
            pages_requested=1, first_detected_at=signal.detected_at)
    if rank > level_rank(latest.max_level):
        return requested(latest)
    if latest.status == "acknowledged":
        return EpisodeAction.UPDATE, _joined(latest, signal, now)
    if latest.repage_count >= max_repages and now - (latest.last_paged_at or latest.opened_at) > window:
        return requested(latest)
    return EpisodeAction.FOLD, _joined(latest, signal, now)


def _joined(episode: CrisisEpisode, signal: CrisisSignal, now: datetime) -> CrisisEpisode:
    """``episode`` with the turn, source, categories and level of ``signal`` added."""
    return replace(
        episode, last_event_at=now, max_level=max(episode.max_level, signal.level, key=level_rank),
        correlation_ids=list(dict.fromkeys([*episode.correlation_ids, signal.correlation_id])),
        sources=_merged(episode.sources, [signal.source]), categories=_merged(episode.categories, signal.categories))


def has_unacknowledged_crisis(episode: CrisisEpisode) -> bool:
    """True when a rise or another crisis came after the last acknowledgement, or after the opening when there was none.

    A sent update changes nothing here: nobody knows whether it was read.
    """
    if episode.status == "open" and (episode.acknowledged_at is not None
                                     or episode.pages_requested - episode.repage_count > 1):
        return True  # a later page than the first one was requested; this does not depend on the clocks of two replicas
    return episode.last_event_at > (episode.acknowledged_at or episode.opened_at)


class AckOutcome(str, Enum):
    """Result of an acknowledge or resolve request."""

    ACKNOWLEDGED = "acknowledged"
    ALREADY_ACKNOWLEDGED = "already_acknowledged"
    RESOLVED = "resolved"
    ALREADY_RESOLVED = "already_resolved"
    EXPIRED = "expired"
    INVALID = "invalid"
    NOT_FOUND = "not_found"
    NEWER_CRISIS = "newer_crisis"
    OWN_ALERT = "own_alert"


@dataclass(frozen=True)
class AckResult:
    """``at`` is when the reported acknowledgement or resolution happened, not when this request was made."""

    outcome: AckOutcome
    alert_id: UUID | None = None
    at: datetime | None = None


# How many counted turns a window remembers. An older one that comes back counts twice.
MAX_REMEMBERED_TURNS = 200


@dataclass
class RiskWindow:
    """The coalesced monitoring window of one user. The field names are the ``risk_alert_windows`` column names.

    ``turn_ids`` are the last counted turns, also those of the windows before: the second event of a turn can come when
    its summary is already out.
    """

    user_id: UUID
    window_started_at: datetime
    last_event_at: datetime
    max_level: str
    assessment_count: int
    categories: list[str]
    status: str = "pending"
    attempts: int = 0
    sent_at: datetime | None = None
    turn_ids: list[UUID] = field(default_factory=list)


def hash_ack_token(raw: str) -> str:
    """The only form of an acknowledgement token that is ever stored."""
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()
