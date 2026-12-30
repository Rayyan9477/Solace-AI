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
  - ``identity_reset_tokens``, when its store is given: the same for ``password_reset_tokens``
    (:meth:`PasswordResetTokenStore.delete_for_user`, MVP-099). A user whose erasure then
    fails can ask for a new link.
  - ``event_tables``, when ``erase_events`` is given: this service's outbox and dead-letter
    rows about the user (``solace_events.erase_user_events``).

The links to external accounts (``oauth_accounts``) are deleted with the users row, in one transaction, and not as a
store: for a user who signed up with Google the link is the only way in, so it must stay while the account is live
(WS-14.F4). The second factor (``user_mfa_factors`` and ``mfa_recovery_codes``, the store ``identity_mfa``) goes with them:
deleted earlier, an erasure that then fails would leave an account that its password alone opens (MVP-344). The report of
the erasure still counts both.

This service's own erasure is the first half. The services in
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
import contextlib
from collections.abc import Awaitable, Callable, Iterator, Mapping, Sequence
from contextvars import ContextVar
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import TYPE_CHECKING, Any, Literal
from uuid import UUID

import structlog

from solace_common.request_context import acting_as_user
from solace_events.schemas import EventMetadata, UserDeletedKafkaEvent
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

    from ..infrastructure.repository import (
        AccountTokenRepository,
        ErasureRequestRepository,
        UserPreferencesRepository,
        UserRepository,
    )
    from ..password_reset import PasswordResetTokenStore

logger = structlog.get_logger(__name__)

# Every service that holds a user's data and must report its erasure. analytics-service holds no PHI store (D-18), but
# dead letters that name the user (WS-18.F2). A request keeps the list it was made with, so a change here holds no
# request open.
EXPECTED_ERASURE_SERVICES = (
    "orchestrator-service",
    "safety-service",
    "therapy-service",
    "diagnosis-service",
    "memory-service",
    "personality-service",
    "notification-service",
    "analytics-service",
)
ERASURE_TRACKER_GROUP = "solace-group-erasure-user-service"

ERASURE_REPEAT_TASK = "erasure_repeats"
# A request that finished before this has no repeat: nothing repeated erasures then (WS-14.F3).
REPEATS_EXIST_SINCE = datetime(2026, 12, 24, tzinfo=UTC)
FIRST_PASS_SECONDS = 30.0  # after the start of the service
# For one repeat, of which this service's own stores get the second: a server that hangs must not hold up the others.
REPEAT_LIMIT_SECONDS = 30.0
REPEAT_ERASE_SECONDS = 20.0
# D-24: every service has erased the user within this time of the request. The last repeat comes an hour before.
CONFIRMED_WITHIN = timedelta(hours=24)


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


# The stores that the current erasure has emptied. A run that is cancelled returns no report, and what is gone stays gone.
_emptied: ContextVar[dict[str, int] | None] = ContextVar("emptied_stores", default=None)


@contextlib.contextmanager
def noting_erased_stores() -> Iterator[dict[str, int]]:
    """The stores that an erasure inside has emptied so far, with their rows. For the audit row of one that is cancelled."""
    stores: dict[str, int] = {}
    token = _emptied.set(stores)
    try:
        yield stores
    finally:
        _emptied.reset(token)


def _register(erasure: UserDataErasure, name: str, delete: Callable[[UUID], Awaitable[int]]) -> None:
    """Register a deleter as the orchestrator calls it: with the user id as text. It logs a failure by its type only."""

    async def _erase(user_id: str) -> int:
        deleted = await delete(UUID(user_id))
        if (stores := _emptied.get()) is not None:
            stores[name] = deleted
        return deleted

    erasure.register(name, _erase)


def build_user_data_erasure(
    user_repository: UserRepository,
    preferences_repository: UserPreferencesRepository,
    *,
    account_token_repository: AccountTokenRepository | None = None,
    password_reset_store: PasswordResetTokenStore | None = None,
    erase_events: Callable[[UUID], Awaitable[int]] | None = None,
) -> UserDataErasure:
    """Build a :class:`UserDataErasure` with the user-service PHI stores registered.

    Args:
        user_repository: Repository owning the ``clinician_patient_assignments`` table.
        preferences_repository: Repository owning the ``user_preferences`` table.
        account_token_repository: Repository owning the ``account_tokens`` table.
        password_reset_store: Store owning the ``password_reset_tokens`` table.
        erase_events: Deletes this service's event rows about the user.

    Returns:
        A configured orchestrator; drive it via ``erase(user_id)`` inside ``acting_as_user(user_id)``.
        It does not touch the users row: see the module docstring.
    """

    async def _erase_user_preferences(user_id: UUID) -> int:
        return 1 if await preferences_repository.delete(user_id) else 0

    erasure = UserDataErasure()
    _register(erasure, "user_preferences", _erase_user_preferences)
    _register(erasure, "clinician_assignments", user_repository.delete_assignments_for_user)
    if account_token_repository is not None:
        _register(erasure, "account_tokens", account_token_repository.delete_for_user)
    if password_reset_store is not None:
        _register(erasure, "identity_reset_tokens", password_reset_store.delete_for_user)
    if erase_events is not None:
        _register(erasure, "event_tables", erase_events)
    return erasure


def unfinished(stores: Mapping[str, int]) -> AuditOutcome:
    """The outcome of an erasure that stopped half way, with the stores that it emptied."""
    return AuditOutcome.PARTIAL if stores else AuditOutcome.ERROR


def erased_stores_details(
    stores: Mapping[str, int], *, request_id: UUID | None = None, reason_code: str | None = None,
) -> dict[str, str | int]:
    """What the audit row of an erasure says: names of stores, how many rows went, and why it stopped if it did."""
    details: dict[str, str | int] = {"stores": ",".join(sorted(stores)), "count": sum(stores.values())}
    if request_id is not None:
        details["erasure_request_id"] = str(request_id)
    if reason_code is not None:
        details["reason_code"] = reason_code
    return details


async def _audit_repeat(
    repeat: ErasureRepeat, stores: Mapping[str, int], *, outcome: AuditOutcome, reason_code: str | None = None,
) -> None:
    """The row of what one repeat erased here, as the other services write theirs. Waits for it a second at most."""
    await audit_runtime.bounded(audit_runtime.audit(
        AuditEventType.ACCOUNT_ERASED_IN_SERVICE, actor_id="user-service", actor_type="service", action="repeat_erasure",
        outcome=outcome, resource_type="user_data", subject_user_id=str(repeat.user_id),
        details={"service": "user-service", "attempt": repeat.repeat_count + 1,
                 **erased_stores_details(stores, request_id=repeat.request_id, reason_code=reason_code)}))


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
    and stays due. A request that some service has not confirmed in time is logged too. Two processes can call this at the
    same time: both erase, one publishes. The reports of the other services do not change a request that is complete.

    Returns:
        Number of repeats published

    Raises:
        Exception: the due requests, or those that are not confirmed, could not be read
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
    # At every pass, so that the alert on the line lasts as long as the request is open (WS-04.F6).
    for request_id in await run_within(requests.unconfirmed(CONFIRMED_WITHIN), REPEAT_LIMIT_SECONDS):
        logger.error("erasure_not_confirmed", request_id=str(request_id))
    return published


async def _repeat_erasure(
    repeat: ErasureRepeat, requests: ErasureRequestRepository, plane: ServiceEventPlane, erasure: UserDataErasure,
    gap: timedelta,
) -> bool:
    """Repeat one erasure; False if it is not due any more: another process has published it.

    What it erases has its audit row before the event goes out: publishing can fail, and the data is gone all the same.
    """
    budget = ErasureBudget(REPEAT_ERASE_SECONDS, parts=len(erasure.store_names))
    with noting_erased_stores() as emptied:
        try:
            with acting_as_user(repeat.user_id):
                report = await erasure.erase(str(repeat.user_id), budget=budget)
        except ErasureIncomplete as exc:
            await _audit_repeat(repeat, exc.report.deleted, reason_code="store_failed",
                                outcome=unfinished(exc.report.deleted))
            raise
        except asyncio.CancelledError:
            await _audit_repeat(repeat, emptied, reason_code="cancelled", outcome=unfinished(emptied))
            raise
    await _audit_repeat(repeat, report.deleted, outcome=AuditOutcome.SUCCESS)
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
