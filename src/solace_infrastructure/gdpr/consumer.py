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

import asyncio
from collections.abc import Awaitable, Callable, Iterable, Mapping
from datetime import UTC, datetime
from typing import TYPE_CHECKING, TypeVar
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

T = TypeVar("T")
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

    The report counts what this attempt erased: 0 for what an earlier one already did. So an attempt that fails or is
    cancelled writes an audit row of its own, with the stores that it emptied: no later one can (WS-13.F6).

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

    async def audit_row(outcome: AuditOutcome, stores: Mapping[str, int], **reason: str) -> None:
        await audit_runtime.audit(
            AuditEventType.ACCOUNT_ERASED_IN_SERVICE,
            actor_id=service_name,
            actor_type="service",
            action="erase_user_data",
            outcome=outcome,
            resource_type="user_data",
            subject_user_id=str(event.user_id),
            details={"service": service_name, "stores": _audit_text(stores), "count": sum(stores.values()),
                     "erasure_request_id": str(request_id), **reason},
        )

    parts = [*erasure.store_names, EVENT_TABLES, *([CACHES] if purge_caches is not None else [])]
    budget = _NotingBudget(ERASE_BUDGET_SECONDS, parts)
    try:
        stores, failed = await _erase_all(event.user_id, erasure, purge_caches, budget)
    except asyncio.CancelledError:  # by a stop of the service, which must not wait long; the row is written without this
        await audit_runtime.bounded(audit_row(_unfinished(budget.erased), budget.erased, reason_code="cancelled"))
        raise
    if failed:
        log.warning("user_erasure_incomplete", failed_stores=failed)
        await audit_row(_unfinished(stores), stores, reason_code="erasure_incomplete")
        raise RetryableEventError(f"erasure incomplete in {service_name}: {', '.join(failed)}")

    await audit_row(AuditOutcome.SUCCESS, stores)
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


class _NotingBudget(ErasureBudget):
    """A budget that notes the rows of each store as it is emptied: a cancelled erasure returns no report.

    ``parts`` are the names of the parts in the order in which they run.
    """

    def __init__(self, seconds: float, parts: list[str]) -> None:
        super().__init__(seconds, parts=len(parts))
        self._names = iter(parts)
        self.erased: dict[str, int] = {}

    async def run(self, part: Awaitable[T]) -> T:
        name = next(self._names)
        result = await super().run(part)
        if isinstance(result, int):  # the caches have no rows
            self.erased[name] = result
        return result


def _unfinished(stores: Mapping[str, int]) -> AuditOutcome:
    """The outcome of an attempt that stopped half way, with the stores that it emptied."""
    return AuditOutcome.PARTIAL if stores else AuditOutcome.ERROR


async def _erase_all(
    user_id: UUID, erasure: UserDataErasure, purge_caches: PurgeCaches | None, budget: ErasureBudget
) -> tuple[dict[str, int], list[str]]:
    """Erase every part as the user: the counts, and the names of the parts that failed.

    Like ``UserDataErasure``, it goes on after a failure: a store that stays down or hangs must not keep the rest
    alive.
    """
    stores: dict[str, int] = {}
    failed: list[str] = []
    with acting_as_user(user_id):
        try:
            stores.update((await erasure.erase(str(user_id), budget=budget)).deleted)
        except ErasureIncomplete as exc:  # it logged each store
            stores.update(exc.report.deleted)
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
