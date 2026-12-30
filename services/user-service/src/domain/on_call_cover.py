"""
Solace-AI User Service - whether somebody is on call (WS-14.F7).

``solace_on_call_primaries`` is on the default registry that ``/metrics`` renders, and the alert NoPrimaryOnCall reads it. It
counts the active clinicians on call who are no backups: those that the crisis pager can reach first. It is NaN until the
first count and after one that failed: 0 always means that there is nobody.

Architecture Layer: Domain
"""
from __future__ import annotations

import asyncio
import math
from collections.abc import Awaitable, Callable

import structlog
from prometheus_client import Gauge

from .erasure import _stopping

logger = structlog.get_logger(__name__)

ON_CALL_COVER_TASK = "on_call_cover"
SAMPLE_SECONDS = 30.0

ON_CALL_PRIMARIES = Gauge("solace_on_call_primaries", "Active primary clinicians on call; NaN when they could not be counted.")
ON_CALL_PRIMARIES.set(math.nan)


async def watch_on_call_cover(count: Callable[[], Awaitable[int]], *, interval_seconds: float = SAMPLE_SECONDS) -> None:
    """Set the gauge every ``interval_seconds`` until cancelled. An error ends the pass, not the task."""
    while True:
        try:
            ON_CALL_PRIMARIES.set(await count())
        except (Exception, asyncio.CancelledError) as exc:
            if _stopping():
                raise asyncio.CancelledError from exc
            ON_CALL_PRIMARIES.set(math.nan)
            logger.warning("on_call_cover_unknown", error_type=type(exc).__name__)
        await asyncio.sleep(interval_seconds)
