"""REV-17 / GDPR right-to-erasure wiring for the user-service.

Builds a :class:`~solace_infrastructure.gdpr.erasure.UserDataErasure` with the
user-service's PHI stores registered under the shared erasure contract
(``src/solace_infrastructure/gdpr/erasure.py``). Each registered deleter HARD-deletes
ALL of one user's rows from a single store and returns the rows removed.

The users row is NOT a store here (MVP-216). ``UserService.delete_user`` anonymises
it (:meth:`UserRepository.anonymize`) as the final step, only after every store below
succeeded. While it was a store, one failed deleter left an anonymised account: the
retry answered USER_NOT_FOUND and the remaining rows were never erased. Now a failed
erasure leaves the account live, and the retry finds it and finishes the job. The row
itself is RETAINED, scrubbed of PII, for FK integrity and legal/audit retention.

``user_preferences`` is under row level security: outside ``acting_as_user(user_id)``
its delete removes 0 rows and reports success. ``delete_user`` sets that context.

Stores:
  - ``user_preferences``: HARD delete of the ``user_preferences`` row(s)
    (:meth:`PostgresUserPreferencesRepository.delete`). Returns 1 when a row was
    removed, 0 when none existed.
  - ``clinician_assignments``: HARD delete of every ``clinician_patient_assignments``
    row referencing the user as patient OR clinician
    (:meth:`UserRepository.delete_assignments_for_user`). This special-category
    relationship must be removed EXPLICITLY: the soft-delete of the users row
    disables the ``ON DELETE CASCADE`` that would otherwise clean these up.
  - ``account_tokens``, when its repository is given: HARD delete of every one-time
    token row (:meth:`AccountTokenRepository.delete_for_user`), explicit for the same
    reason.
  - ``event_tables``, when ``erase_events`` is given: this service's outbox and dead-letter
    rows about the user (``solace_events.erase_user_events``).
  - ``oauth_accounts``, when its repository is given: HARD delete of the links to external
    accounts (migration 004), explicit for the same reason.

This service's own erasure is the first half. The seven services in
``EXPECTED_ERASURE_SERVICES`` erase their data on ``user.deleted`` and each answers with
``user.erasure.completed``; an erasure is complete when all of them have (MVP-029, D-24).

A chat turn that was running, a queued page or a late event can still store the user's data after that, and no service
refuses it. So the whole erasure is repeated 1 hour and 23 hours later (:func:`repeat_due_erasures`, WS-14.F3).

Designated PHI stores intentionally NOT registered here, with rationale (so the
omission is explicit, never silent):
  - ``consent_records``: immutable audit trail retained under GDPR Art. 17(3)(b)
    (legal-obligation exemption); has no delete path.
  - ``user_notification_preferences`` (migration 001, a REAL separate table — NOT
    columns on ``user_preferences``): has NO active write path in either the
    user-service or notification-service repositories today, so nothing is
    persisted to erase. Wire a deleter under the owning service when a write path
    is added.
"""
from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import TYPE_CHECKING, Any, Literal
from uuid import UUID

import structlog

from solace_common.request_context import acting_as_user
from solace_events.schemas import EventMetadata, UserDeletedKafkaEvent
from solace_infrastructure.gdpr.erasure import ErasureBudget, UserDataErasure, run_within

if TYPE_CHECKING:
    from solace_events.service_plane import ServiceEventPlane

    from ..infrastructure.repository import (
        AccountTokenRepository,
        ErasureRequestRepository,
        UserPreferencesRepository,
        UserRepository,
    )

logger = structlog.get_logger(__name__)

# Every service that holds a user's data and must report its erasure. Not analytics-service: it holds no PHI (D-18).
EXPECTED_ERASURE_SERVICES = (
    "orchestrator-service",
    "safety-service",
    "therapy-service",
    "diagnosis-service",
    "memory-service",
    "personality-service",
    "notification-service",
)
ERASURE_TRACKER_GROUP = "solace-group-erasure-user-service"

ERASURE_REPEAT_TASK = "erasure_repeats"
# A request that finished before this has no repeat: nothing repeated erasures then (WS-14.F3).
REPEATS_EXIST_SINCE = datetime(2026, 12, 24, tzinfo=UTC)
FIRST_PASS_SECONDS = 30.0  # after the start of the service
# For one repeat, of which this service's own stores get the second: a server that hangs must not hold up the others.
REPEAT_LIMIT_SECONDS = 30.0
REPEAT_ERASE_SECONDS = 20.0


@dataclass(frozen=True)
class ServiceCompletion:
    """One service's report that it erased the user's data. ``stores`` holds store names and row counts only."""

    service_name: str
    completed_at: datetime
    stores: dict[str, int]


@dataclass(frozen=True)
class ErasureStatus:
    """Where an erasure request stands. ``services`` has every expected service; None is one that has not reported."""

    request_id: UUID
    user_id: UUID
    status: Literal["fanout", "complete"]
    requested_at: datetime
    completed_at: datetime | None
    services: dict[str, ServiceCompletion | None]


@dataclass(frozen=True)
class ErasureRepeat:
    """An erasure that is due to be repeated. ``repeat_count`` is the number of repeats already published."""

    request_id: UUID
    user_id: UUID
    reason: str
    repeat_count: int


def _by_uuid(delete: Callable[[UUID], Awaitable[int]]) -> Callable[[str], Awaitable[int]]:
    """The deleter as the orchestrator calls it: with the user id as text. It logs a failure by its type only."""

    async def _erase(user_id: str) -> int:
        return await delete(UUID(user_id))

    return _erase


def build_user_data_erasure(
    user_repository: UserRepository,
    preferences_repository: UserPreferencesRepository,
    *,
    account_token_repository: AccountTokenRepository | None = None,
    erase_events: Callable[[UUID], Awaitable[int]] | None = None,
    oauth_account_repository: Any = None,
) -> UserDataErasure:
    """Build a :class:`UserDataErasure` with the user-service PHI stores registered.

    Args:
        user_repository: Repository owning the ``clinician_patient_assignments`` table.
        preferences_repository: Repository owning the ``user_preferences`` table.
        account_token_repository: Repository owning the ``account_tokens`` table.
        erase_events: Deletes this service's event rows about the user.
        oauth_account_repository: Repository owning the ``oauth_accounts`` table (WS-08.12).

    Returns:
        A configured orchestrator; drive it via ``erase(user_id)`` inside ``acting_as_user(user_id)``.
        It does not touch the users row: see the module docstring.
    """

    async def _erase_user_preferences(user_id: UUID) -> int:
        return 1 if await preferences_repository.delete(user_id) else 0

    erasure = UserDataErasure()
    erasure.register("user_preferences", _by_uuid(_erase_user_preferences))
    erasure.register("clinician_assignments", _by_uuid(user_repository.delete_assignments_for_user))
    if account_token_repository is not None:
        erasure.register("account_tokens", _by_uuid(account_token_repository.delete_for_user))
    if oauth_account_repository is not None:
        erasure.register("oauth_accounts", _by_uuid(oauth_account_repository.delete_for_user))
    if erase_events is not None:
        erasure.register("event_tables", _by_uuid(erase_events))
    return erasure


def _stopping() -> bool:
    """Whether somebody cancelled the current task. A client can also raise ``CancelledError`` by itself."""
    task = asyncio.current_task()
    return task is not None and task.cancelling() > 0


async def repeat_due_erasures(
    requests: ErasureRequestRepository, plane: ServiceEventPlane, erasure: UserDataErasure, delays: Sequence[timedelta],
) -> int:
    """
    Repeat every erasure that is due: erase again here, and publish ``user.deleted`` again for the other services.

    ``delays`` count from the request, and a repeat also waits until the last event was sent the first delay ago: after
    an outage of the broker or of this service the events do not go out together. A repeat that fails or hangs is logged
    and stays due. Two processes can call this at the same time: both erase, one publishes. The reports of the other services do not change a request that is complete.

    Returns:
        Number of repeats published

    Raises:
        Exception: the due requests could not be read
    """
    due = await run_within(requests.due_repeats(delays, finished_since=REPEATS_EXIST_SINCE), REPEAT_LIMIT_SECONDS)
    published = 0
    for repeat in due:
        try:
            published += await run_within(
                _repeat_erasure(repeat, requests, plane, erasure, delays[0]), REPEAT_LIMIT_SECONDS)
        except (Exception, asyncio.CancelledError) as exc:
            if _stopping():
                raise asyncio.CancelledError from exc
            # Type only: a database error can quote a row.
            logger.warning("erasure_repeat_failed", request_id=str(repeat.request_id), error_type=type(exc).__name__)
    return published


async def _repeat_erasure(
    repeat: ErasureRepeat, requests: ErasureRequestRepository, plane: ServiceEventPlane, erasure: UserDataErasure,
    gap: timedelta,
) -> bool:
    """Repeat one erasure; False if it is not due any more: another process has published it."""
    budget = ErasureBudget(REPEAT_ERASE_SECONDS, parts=len(erasure.store_names))
    with acting_as_user(repeat.user_id):
        report = await erasure.erase(str(repeat.user_id), budget=budget)
    # The metadata brings a new event id: a consumer skips one that it has handled.
    event = UserDeletedKafkaEvent(
        user_id=repeat.user_id,
        reason=repeat.reason,
        metadata=EventMetadata(correlation_id=repeat.request_id, source_service="user-service"),
    )

    async def _publish(conn: Any) -> None:
        await plane.publish(event, conn=conn)

    if not await requests.record_repeat(repeat, gap=gap, publish=_publish):
        return False
    logger.info("erasure_repeated", request_id=str(repeat.request_id), repeat=repeat.repeat_count + 1,
                total_deleted=report.total_deleted)
    return True


async def repeat_erasures_forever(repeat_due: Callable[[], Awaitable[int]], *, interval_seconds: float) -> None:
    """Call ``repeat_due`` every ``interval_seconds`` until cancelled, which is safe at any point: a repeat commits
    whole or not at all. An error ends the pass, not the task."""
    await asyncio.sleep(FIRST_PASS_SECONDS)
    while True:
        try:
            await repeat_due()
        except (Exception, asyncio.CancelledError) as exc:
            if _stopping():
                raise asyncio.CancelledError from exc
            logger.warning("erasure_repeat_pass_failed", error_type=type(exc).__name__)
        await asyncio.sleep(interval_seconds)
