"""The erasure consumer of every service that holds patient data (IF-16, MVP-029).

    register_user_erasure_consumer(runtime.event_plane, service_name="therapy-service", erasure=erasure)
    watch_late_consumer(runtime, erasure_group_id("therapy-service"))

On ``user.deleted`` the service erases its stores, its event rows and its caches as that user, writes an audit row and
publishes ``user.erasure.completed``. An erasure that is not complete is never reported: the event is tried again, and
then dead-lettered, from where the reaper tries it again.

Every deleter must be safe to repeat: each attempt starts from the beginning. The parts of an attempt share
``ERASE_BUDGET_SECONDS``; one that hangs is cut off and named like one that raises, and the others still run. Each
part after it then has 3 s or less (see ``ErasureBudget``), so a deleter must normally end within that.

Not exported by the package, which the domain layers import: this module pulls in the event plane.
"""
from __future__ import annotations

from collections.abc import Awaitable, Callable, Iterable
from datetime import UTC, datetime
from typing import TYPE_CHECKING
from uuid import UUID

import structlog

from solace_common.request_context import acting_as_user
from solace_events.errors import (
    EventPlaneNotStartedError,
    EventPublishError,
    NonRetryableEventError,
    RetryableEventError,
)
from solace_events.schemas import BaseEvent, EventMetadata, UserErasureCompletedKafkaEvent
from solace_events.service_plane import erase_user_events, record_publish_failure
from solace_infrastructure.gdpr.erasure import (
    ErasureBudget,
    ErasureIncomplete,
    UserDataErasure,
    run_within,
)
from solace_security import audit_runtime
from solace_security.audit import AuditEventType, AuditOutcome

if TYPE_CHECKING:
    from solace_events.service_plane import ServiceEventPlane
    from solace_infrastructure.runtime.bootstrap import ServiceRuntime

logger = structlog.get_logger(__name__)

USER_EVENTS_TOPIC = "solace.users"
USER_DELETED = "user.deleted"
# The names under which the parts that are not a registered store are reported.
EVENT_TABLES = "event_tables"
CACHES = "caches"

# The consumer cancels an attempt after 30 s, and then nothing says which part hung. So these two and the 5 s of
# ``audit()`` end before that.
ERASE_BUDGET_SECONDS = 20.0
REPORT_BUDGET_SECONDS = 4.0

PurgeCaches = Callable[[UUID], Awaitable[None]]

_MAX_AUDIT_TEXT = 128  # the audit trail redacts a longer value


def erasure_group_id(service_name: str) -> str:
    """The consumer group of the service's erasure. One per service: each of them must get every event."""
    return f"solace-group-erasure-{service_name}"


async def handle_user_deleted(
    event: BaseEvent,
    *,
    plane: ServiceEventPlane,
    service_name: str,
    erasure: UserDataErasure,
    purge_caches: PurgeCaches | None = None,
) -> UserErasureCompletedKafkaEvent | None:
    """Erase the user of a ``user.deleted`` event and report it; returns the report, or None for another event.

    The report counts what this attempt erased: 0 for what an earlier one already did.

    Raises:
        RetryableEventError: a part failed or hung, or the report was not captured. The text goes into the dead
            letter: it names the parts, never the user or the error's text.
        NonRetryableEventError: the service registered no store.
    """
    if event.event_type != USER_DELETED:
        return None
    request_id = event.metadata.correlation_id
    log = logger.bind(service=service_name, erasure_request_id=str(request_id))
    if not erasure.store_names:
        log.error("user_erasure_has_no_stores")
        raise NonRetryableEventError(f"{service_name} registered no store to erase")

    stores, failed = await _erase_all(event.user_id, erasure, purge_caches)
    if failed:
        log.warning("user_erasure_incomplete", failed_stores=failed)
        raise RetryableEventError(f"erasure incomplete in {service_name}: {', '.join(failed)}")

    await audit_runtime.audit(
        AuditEventType.ACCOUNT_ERASED_IN_SERVICE,
        actor_id=service_name,
        actor_type="service",
        action="erase_user_data",
        outcome=AuditOutcome.SUCCESS,
        resource_type="user_data",
        subject_user_id=str(event.user_id),
        details={"service": service_name, "stores": _audit_text(stores), "count": sum(stores.values()),
                 "erasure_request_id": str(request_id)},
    )
    completed = UserErasureCompletedKafkaEvent(
        user_id=event.user_id,
        service_name=service_name,
        erasure_request_id=request_id,
        stores=stores,
        completed_at=datetime.now(UTC),
        metadata=EventMetadata(correlation_id=request_id, causation_id=event.metadata.event_id,
                               source_service=service_name),
    )
    try:
        await run_within(plane.publish(completed), REPORT_BUDGET_SECONDS)
    except (EventPublishError, EventPlaneNotStartedError, TimeoutError) as exc:
        if isinstance(exc, TimeoutError):  # given up here; ``publish`` counts the other two
            record_publish_failure(service_name)
        log.warning("user_erasure_not_reported", error_type=type(exc).__name__)
        raise RetryableEventError(f"{service_name} could not report its erasure") from None
    log.info("user_erasure_completed", stores=sorted(stores))
    return completed


async def _erase_all(
    user_id: UUID, erasure: UserDataErasure, purge_caches: PurgeCaches | None
) -> tuple[dict[str, int], list[str]]:
    """Erase every part as the user: the counts, and the names of the parts that failed.

    Like ``UserDataErasure``, it goes on after a failure: a store that stays down or hangs must not keep the rest
    alive.
    """
    stores: dict[str, int] = {}
    failed: list[str] = []
    budget = ErasureBudget(ERASE_BUDGET_SECONDS, parts=len(erasure.store_names) + 1 + (purge_caches is not None))
    with acting_as_user(user_id):
        try:
            stores.update((await erasure.erase(str(user_id), budget=budget)).deleted)
        except ErasureIncomplete as exc:  # it logged each store
            failed.extend(sorted(exc.failed))
        try:
            stores[EVENT_TABLES] = await budget.run(erase_user_events(user_id))
        except Exception as exc:
            failed.append(_part_failed(EVENT_TABLES, exc))
        if purge_caches is not None:  # last: a cache filled from a store that is still there would survive
            try:
                await budget.run(purge_caches(user_id))
            except Exception as exc:
                failed.append(_part_failed(CACHES, exc))
    return stores, failed


def _part_failed(name: str, exc: Exception) -> str:
    # Type only: a database error can quote a row.
    logger.error("erasure_store_failed", store=name, error_type=type(exc).__name__)
    return name


def _audit_text(names: Iterable[str]) -> str:
    """The sorted names, cut to what the audit trail stores."""
    text = ",".join(sorted(names))
    if len(text) <= _MAX_AUDIT_TEXT:
        return text
    more = ",..."
    return text[:_MAX_AUDIT_TEXT - len(more) + 1].rpartition(",")[0] + more


def register_user_erasure_consumer(
    plane: ServiceEventPlane,
    *,
    service_name: str,
    erasure: UserDataErasure,
    purge_caches: PurgeCaches | None = None,
) -> None:
    """Erase in this service every user whose account is deleted (see ``handle_user_deleted``).

    ``service_name`` must be the plane's own: the outbox refuses the report of another service. In a lifespan, call
    ``watch_late_consumer`` next.
    """

    async def on_user_deleted(event: BaseEvent) -> None:
        await handle_user_deleted(event, plane=plane, service_name=service_name, erasure=erasure,
                                  purge_caches=purge_caches)

    plane.subscribe(USER_EVENTS_TOPIC, [USER_DELETED], on_user_deleted, group_id=erasure_group_id(service_name),
                    max_attempts=5)


def watch_late_consumer(runtime: ServiceRuntime, group_id: str) -> None:
    """Let ``/live`` report a dead consumer of ``group_id``, a group subscribed after the runtime started.

    The runtime registers the tasks of the plane before a service subscribes. Without a plane, or without a running
    consumer of the group, this does nothing; ``/ready`` reports those.
    """
    plane = runtime.event_plane
    task_name = f"consumer:{group_id}"
    if plane is None or (task := plane.long_running_tasks().get(task_name)) is None:
        return
    runtime.register_background_task(task_name, task)
    # Closers run in reverse order: this lets the handler in hand finish before the task is cancelled.
    runtime.register_shutdown("event_plane_drain", plane.stop)
