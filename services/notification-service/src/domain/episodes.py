"""
Solace-AI Notification Service - Crisis episodes, acknowledgement results and risk windows (MVP-082, IF-09).

Plain records of slot 015: ids, codes, times and counters only. A display name, an address or message text must never
be added to them.

Architecture Layer: Domain
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from uuid import UUID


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


class AckOutcome(str, Enum):
    """Result of an acknowledge or resolve request."""

    ACKNOWLEDGED = "acknowledged"
    ALREADY_ACKNOWLEDGED = "already_acknowledged"
    RESOLVED = "resolved"
    ALREADY_RESOLVED = "already_resolved"
    EXPIRED = "expired"
    INVALID = "invalid"
    NOT_FOUND = "not_found"


@dataclass(frozen=True)
class AckResult:
    """``at`` is when the reported acknowledgement or resolution happened, not when this request was made."""

    outcome: AckOutcome
    alert_id: UUID | None = None
    at: datetime | None = None


@dataclass
class RiskWindow:
    """The coalesced monitoring window of one user. The field names are the ``risk_alert_windows`` column names."""

    user_id: UUID
    window_started_at: datetime
    last_event_at: datetime
    max_level: str
    assessment_count: int
    categories: list[str]
    status: str = "pending"
    attempts: int = 0
    sent_at: datetime | None = None


def hash_ack_token(raw: str) -> str:
    """The only form of an acknowledgement token that is ever stored."""
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()
