"""The ``escalation_reason`` format (IF-06, crisis-review F10).

An escalation reason carries the escalation source, the level and the risk category codes,
never message text: ``"<source>:<LEVEL>"`` or ``"<source>:<LEVEL>:<code>,<code>"`` with the
codes sorted. ``"unspecified"`` is the only other value an ``escalation_reason`` may carry.
Every producer formats with ``format_escalation_reason`` and every consumer parses with
``parse_escalation_reason``, so there is one definition.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from enum import Enum
from typing import Literal

from .fusion import CATEGORIES

ESCALATION_REASON_PATTERN: re.Pattern[str] = re.compile(
    r"^(auto|manual):(NONE|LOW|ELEVATED|MEDIUM|HIGH|CRITICAL)(:[a-z_]+(,[a-z_]+)*)?$"
)

_SOURCES = frozenset({"auto", "manual"})
_LEVELS = frozenset({"NONE", "LOW", "ELEVATED", "MEDIUM", "HIGH", "CRITICAL"})


def format_escalation_reason(source: Literal["auto", "manual"], level: str, categories: Iterable[str]) -> str:
    """Return ``"<source>:<LEVEL>"`` plus ``":"`` and the sorted category codes, if any.

    ``level`` may be a ``CrisisLevel`` or its string value in any case. Category values that
    are not codes in ``CATEGORIES`` (free text included) are dropped, and duplicates are kept
    once. A source other than ``auto``/``manual`` or an unknown level raises ``ValueError``,
    so every string this returns is one ``parse_escalation_reason`` accepts.
    """
    if source not in _SOURCES:
        raise ValueError("escalation source must be 'auto' or 'manual'")
    raw_level = level.value if isinstance(level, Enum) else level
    level_name = raw_level.upper() if isinstance(raw_level, str) else ""
    if level_name not in _LEVELS:
        raise ValueError("escalation level is not a known crisis level")
    codes = sorted({code for code in categories if isinstance(code, str) and code in CATEGORIES})
    reason = f"{source}:{level_name}"
    if codes:
        reason += ":" + ",".join(codes)
    return reason


def parse_escalation_reason(reason: str) -> tuple[str, str, tuple[str, ...]] | None:
    """Return ``(source, level, sorted codes)`` for a well-formed reason, else ``None``.

    The whole string must match ``ESCALATION_REASON_PATTERN`` (a trailing newline does not)
    and every code must be in ``CATEGORIES``. Total: never raises, for any input.
    """
    if not isinstance(reason, str):
        return None
    match = ESCALATION_REASON_PATTERN.fullmatch(reason)
    if match is None:
        return None
    source, level, tail = match.group(1), match.group(2), match.group(3)
    codes = tail[1:].split(",") if tail else []
    if any(code not in CATEGORIES for code in codes):
        return None
    return source, level, tuple(sorted(set(codes)))


__all__ = ["ESCALATION_REASON_PATTERN", "format_escalation_reason", "parse_escalation_reason"]
