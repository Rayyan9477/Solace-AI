"""REV-17: analytics-service GDPR right-to-erasure wiring.

On ``user.deleted`` (``register_account_erasure``, WS-18.F2) the running service deletes the event rows that its
consumer groups hold about the user, above all dead letters, and reports ``user.erasure.completed``. That is all it holds
about a person: the counters name nobody, and no event store is wired. It writes no audit row, because the service has
no audit trail; user-service records the report. What follows is about the ClickHouse store, which nothing wires today.

The analytics service persists one user-tagged store: the ClickHouse
``analytics_events`` table (raw per-user events, including their payloads). This
module registers that store's delete (``AnalyticsRepository.delete_user_data``)
with the shared, fail-loud :class:`UserDataErasure` orchestrator so a failed
store delete is NEVER reported as a completed erasure and a completion audit
fires only on full success.

This is additive: the delete SQL lives in ``repository.py``; the factory here
only adapts ``delete_user_data`` into a :data:`StoreDeleter` and registers it,
and :func:`erase_user_analytics_data` drives an erase through
``UserDataErasure.erase``.

Scope note — why one store: metrics (``analytics_metrics``) and aggregations
(``analytics_aggregations``) hold ANONYMOUS aggregate counters with no user_id
column (verified in models.py / consumer.py / aggregations.py), so they are not
personal data under GDPR Art. 17 and are correctly excluded (see
``repository.USER_TAGGED_TABLES``). Live ClickHouse verification of the mutation
is deferred to Stage 3 (staging); unit tests assert the constructed
``ALTER ... DELETE WHERE user_id`` statements against a fake client.
"""
from __future__ import annotations

from datetime import UTC, datetime
from typing import TYPE_CHECKING, Callable, Optional
from uuid import UUID

import structlog

from solace_common.request_context import acting_as_user
from solace_events.errors import EventPlaneNotStartedError, EventPublishError, RetryableEventError
from solace_events.schemas import BaseEvent, EventMetadata, UserErasureCompletedKafkaEvent
from solace_events.service_plane import erase_user_events, record_publish_failure
from solace_infrastructure.gdpr import ErasureReport, UserDataErasure
from solace_infrastructure.gdpr.consumer import (
    ERASE_BUDGET_SECONDS,
    EVENT_TABLES,
    REPORT_BUDGET_SECONDS,
    USER_DELETED,
    USER_EVENTS_TOPIC,
    erasure_group_id,
)
from solace_infrastructure.gdpr.erasure import run_within

if TYPE_CHECKING:
    from repository import AnalyticsRepository

    from solace_events.service_plane import ServiceEventPlane

logger = structlog.get_logger(__name__)

SERVICE_NAME = "analytics-service"

# Registered store name for the analytics ClickHouse tables. The user-tagged
# ``analytics_events`` rows are removed by one repository call, so they are
# erased as a single named store.
ANALYTICS_CLICKHOUSE_STORE = "analytics_clickhouse"


def build_user_data_erasure(repository: "AnalyticsRepository") -> UserDataErasure:
    """Build the analytics service's GDPR right-to-erasure orchestrator.

    Registers exactly one store — the analytics ClickHouse tables — whose deleter
    wraps ``repository.delete_user_data`` and returns the rows-deleted count. The
    shared :class:`UserDataErasure` then guarantees the fail-loud contract: if the
    delete fails, :meth:`UserDataErasure.erase` raises ``ErasureIncomplete``
    carrying the partial report rather than reporting a completed erasure.
    """
    erasure = UserDataErasure()

    async def _delete_analytics_clickhouse(user_id: str) -> int:
        # erase() normalizes user_id to a str before dispatch; the repository
        # delete accepts str|UUID and binds it as the ClickHouse %(user_id)s
        # param, so pass the normalized value straight through.
        return int(await repository.delete_user_data(user_id))

    erasure.register(ANALYTICS_CLICKHOUSE_STORE, _delete_analytics_clickhouse)
    return erasure


async def erase_user_analytics_data(
    user_id: UUID | str,
    *,
    repository: "AnalyticsRepository",
    audit_emit: Optional[Callable[[ErasureReport], object]] = None,
) -> ErasureReport:
    """Erase one user's analytics data, driving everything through the orchestrator.

    This is the service-level erase entry point (the analog of a delete
    endpoint's / domain method's erase path): it builds the registry and runs
    :meth:`UserDataErasure.erase`, so a failed store delete raises
    ``ErasureIncomplete`` and the completion audit fires only on full success.
    """
    erasure = build_user_data_erasure(repository)
    return await erasure.erase(user_id, audit_emit=audit_emit)


async def _on_user_deleted(event: BaseEvent, plane: "ServiceEventPlane") -> None:
    """Erase the event rows about a deleted user, and report it.

    Raises:
        RetryableEventError: the rows were not all deleted, or the report was not captured. The text goes into the dead
            letter, so it names no user and quotes no error.
    """
    if event.event_type != USER_DELETED:
        return
    request_id = event.metadata.correlation_id
    log = logger.bind(service=SERVICE_NAME, erasure_request_id=str(request_id))
    try:
        with acting_as_user(event.user_id):
            rows = await run_within(erase_user_events(event.user_id, holds_crisis_pages=False), ERASE_BUDGET_SECONDS)
    except Exception as exc:
        log.warning("user_erasure_incomplete", failed_stores=[EVENT_TABLES], error_type=type(exc).__name__)
        raise RetryableEventError(f"erasure incomplete in {SERVICE_NAME}: {EVENT_TABLES}") from None
    completed = UserErasureCompletedKafkaEvent(
        user_id=event.user_id,
        service_name=SERVICE_NAME,
        erasure_request_id=request_id,
        stores={EVENT_TABLES: rows},
        completed_at=datetime.now(UTC),
        metadata=EventMetadata(correlation_id=request_id, causation_id=event.metadata.event_id,
                               source_service=SERVICE_NAME),
    )
    try:
        await run_within(plane.publish(completed), REPORT_BUDGET_SECONDS)
    except (EventPublishError, EventPlaneNotStartedError, TimeoutError) as exc:
        if isinstance(exc, TimeoutError):  # given up here; ``publish`` counts the other two
            record_publish_failure(SERVICE_NAME)
        log.warning("user_erasure_not_reported", error_type=type(exc).__name__)
        raise RetryableEventError(f"{SERVICE_NAME} could not report its erasure") from None
    log.info("user_erasure_completed", stores=[EVENT_TABLES])


def register_account_erasure(plane: "ServiceEventPlane") -> str:
    """Subscribe the erasure of deleted accounts on the plane; returns the consumer group."""
    group_id = erasure_group_id(SERVICE_NAME)

    async def on_user_deleted(event: BaseEvent) -> None:
        await _on_user_deleted(event, plane)

    plane.subscribe(USER_EVENTS_TOPIC, [USER_DELETED], on_user_deleted, group_id=group_id, max_attempts=5)
    return group_id
