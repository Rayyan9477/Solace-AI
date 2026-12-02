"""Risk categories, risk signals and max-only fusion (IF-07, MVP-030, D-05).

Fusion is the maximum of the signals' levels. A signal can raise the fused level but never
lower it: an LLM, a fallback or a stub signal that reports a low level, or fails and reports
its default, leaves a higher level from any other signal standing. ``reliable`` is carried so
callers can mark a degraded result; it is never used to discount a level.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from types import MappingProxyType

from solace_common.enums import CrisisLevel

#: The risk category codes. They are the only category values that may leave a service in an
#: event, an escalation reason or a log line; free text never does.
CATEGORIES: frozenset[str] = frozenset(
    {
        "suicidal_ideation",
        "suicide_plan",
        "means_access",
        "self_harm",
        "overdose",
        "homicidal_ideation",
        "abuse_disclosure",
        "imminent_danger",
        "hopelessness",
    }
)

_RANKS: Mapping[CrisisLevel, int] = MappingProxyType(
    {
        CrisisLevel.NONE: 0,
        CrisisLevel.LOW: 1,
        CrisisLevel.ELEVATED: 2,
        CrisisLevel.HIGH: 3,
        CrisisLevel.CRITICAL: 4,
    }
)


def level_rank(level: CrisisLevel) -> int:
    """Return the severity rank of ``level``: NONE 0, LOW 1, ELEVATED 2, HIGH 3, CRITICAL 4.

    A level's string value (``"HIGH"``) is accepted; any other value raises ``ValueError``.
    """
    return _RANKS[CrisisLevel(level)]


@dataclass(frozen=True)
class RiskSignal:
    """One detector's view of a message: who said it, the level, its confidence, its health.

    ``level`` is stored as a ``CrisisLevel``; a string value is converted and an unknown one
    raises ``ValueError`` at construction, so fusion never sees an unrankable level.
    """

    source: str
    level: CrisisLevel
    confidence: float
    reliable: bool

    def __post_init__(self) -> None:
        object.__setattr__(self, "level", CrisisLevel(self.level))


def fuse_risk(signals: Iterable[RiskSignal]) -> CrisisLevel:
    """Return the highest level among ``signals`` (``NONE`` when there are none).

    Max-only: order, confidence and ``reliable`` do not affect the result, and adding a
    signal can never produce a lower level.
    """
    fused = CrisisLevel.NONE
    for signal in signals:
        level = CrisisLevel(signal.level)
        if _RANKS[level] > _RANKS[fused]:
            fused = level
    return fused


__all__ = ["CATEGORIES", "RiskSignal", "fuse_risk", "level_rank"]
