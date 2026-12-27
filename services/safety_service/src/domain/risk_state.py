"""What the safety service keeps about the risk of a user: levels, one time and a count, never a text (WS-12.15, MVP-175).

It lives in the domain, because the infrastructure imports the domain. ``PostgresRiskStateRepository`` stores it.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from datetime import datetime
from typing import Any, Protocol
from uuid import UUID

# How many levels are kept, for the trajectory signal.
RECENT_LEVELS = 5


@dataclass(frozen=True)
class RiskState:
    """The last HIGH or CRITICAL turn of a user, how many there were, and the levels of the last turns, the oldest first."""

    user_id: UUID
    last_crisis_level: str | None = None
    last_crisis_at: datetime | None = None
    crisis_events: int = 0
    recent_levels: tuple[str, ...] = ()

    def merged_with(self, stored: RiskState | None) -> RiskState:
        """This state over ``stored``: the newer crisis and the higher count win. The levels are those of this one."""
        if stored is None:
            return self
        is_newer = self.last_crisis_at is not None and (
            stored.last_crisis_at is None or self.last_crisis_at > stored.last_crisis_at)
        crisis = self if is_newer else stored
        return replace(self, last_crisis_level=crisis.last_crisis_level, last_crisis_at=crisis.last_crisis_at,
                       crisis_events=max(self.crisis_events, stored.crisis_events))

    def as_history(self) -> dict[str, Any]:
        """The last crisis in the form that the crisis watch of the detector reads, which a request body has too."""
        if self.last_crisis_level is None:
            return {}
        return {"last_crisis_level": self.last_crisis_level,
                "last_crisis_time": self.last_crisis_at.isoformat() if self.last_crisis_at else None}


class RiskStateRepository(Protocol):
    """One state per user. Each call acts as that user, whoever the caller is."""

    async def load(self, user_id: UUID) -> RiskState | None:
        """The stored state, or None when the user has none."""

    async def save(self, state: RiskState) -> None:
        """Store ``state``, merged as ``RiskState.merged_with`` does it."""
