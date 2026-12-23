"""
Solace-AI Notification Service - Safety events (IF-05, IF-09).

One subscription on the service's event plane turns safety events into crisis pages (HIGH and CRITICAL) or entries of
the monitoring digest (below that). The plane owns the connection, the retries, the ledger and the dead letters.

An event may hold message text in its indicators and reasons, so nothing here logs or passes on event content: only
category codes leave this module.
"""
from __future__ import annotations

import os
from collections.abc import Awaitable, Callable
from dataclasses import replace
from typing import TYPE_CHECKING

import structlog

try:
    from solace_events.schemas import BaseEvent
    _KAFKA_AVAILABLE = True
except ImportError:
    _KAFKA_AVAILABLE = False
    structlog.get_logger(__name__).error(
        "kafka_import_failed", package="solace_events",
        hint="Install solace_events for Kafka consumer support")
    from solace_security.production_guards import is_strict_environment

    # D-14 (WS-04.F2, SEC-4): strict = the service's own NOTIFICATION_SERVICE_ENV OR the bare ENVIRONMENT.
    if is_strict_environment(os.environ.get("NOTIFICATION_SERVICE_ENV") or "") or is_strict_environment():
        raise RuntimeError("solace_events package required in staging and production")

from solace_clinical import CATEGORIES, level_rank, parse_escalation_reason
from solace_common.enums import CrisisLevel

from .domain.crisis_paging import CrisisPager, CrisisSignal

if TYPE_CHECKING:
    from solace_events.service_plane import ServiceEventPlane

    from .domain.monitoring import RiskDigest

logger = structlog.get_logger(__name__)

SAFETY_TOPIC = "solace.safety"
# The lag, dead-letter and stalled-consumer alerts (WS-04.7, WS-06.10) watch this group by name.
NOTIFICATION_GROUP = "solace-group-notifications"

CRISIS_DETECTED = "safety.crisis.detected"
ESCALATION_TRIGGERED = "safety.escalation.triggered"
ASSESSMENT_COMPLETED = "safety.assessment.completed"
SAFETY_EVENT_TYPES = (CRISIS_DETECTED, ESCALATION_TRIGGERED, ASSESSMENT_COMPLETED)


async def handle_safety_event(event: BaseEvent, *, pager: CrisisPager, monitor: Callable[..., Awaitable[None]]) -> None:
    """Page for HIGH and CRITICAL, note ELEVATED detections and lower escalations for the digest, ignore the rest.

    ``monitor`` gets ``user_id``, ``level``, ``categories`` (codes only) and ``correlation_id``. Unexpected errors are
    raised: the plane then runs the event again and in the end keeps it as a dead letter. A second run is safe, the
    pager knows the event's turn.
    """
    if event.event_type == CRISIS_DETECTED:
        signal, raw_level, indicators = CrisisSignal.from_crisis_event(event), event.crisis_level, event.trigger_indicators
        if signal is not None and not signal.categories:
            # A producer that has no code for a flag sends no indicator. The crisis has a basis all the same.
            signal = replace(signal, indicators_dropped=True)
    elif event.event_type == ESCALATION_TRIGGERED:
        parsed = parse_escalation_reason(event.escalation_reason)
        signal, raw_level = CrisisSignal.from_escalation_event(event), event.priority
        indicators = parsed[2] if parsed is not None else ()
    elif event.event_type == ASSESSMENT_COMPLETED:
        signal, raw_level = CrisisSignal.from_assessment_event(event), event.risk_level
        indicators = [factor.evidence for factor in event.risk_factors]
    else:
        return
    if signal is not None:
        await pager.handle_detection(signal)
        return
    level = CrisisLevel.from_string(raw_level)  # an escalation's MEDIUM is ELEVATED
    if event.event_type != ESCALATION_TRIGGERED and level_rank(level) < level_rank(CrisisLevel.ELEVATED):
        return
    await monitor(user_id=event.user_id, level=level.value, categories=sorted(CATEGORIES.intersection(indicators)),
                  correlation_id=event.metadata.correlation_id)


def register_safety_handlers(plane: ServiceEventPlane, *, pager: CrisisPager, digest: RiskDigest,
                             topic: str = SAFETY_TOPIC, group_id: str = NOTIFICATION_GROUP) -> None:
    """Subscribe the crisis pager and the monitoring digest to the safety events."""

    async def handle(event: BaseEvent) -> None:
        await handle_safety_event(event, pager=pager, monitor=digest.record)

    plane.subscribe(topic, SAFETY_EVENT_TYPES, handle, group_id=group_id)
    logger.info("safety_handlers_registered", topic=topic, consumer_group=group_id)
