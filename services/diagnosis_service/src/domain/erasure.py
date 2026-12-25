"""REV-17: diagnosis-service GDPR right-to-erasure wiring.

The diagnosis service owns two durable stores for a user's PHI: the live sessions in
Redis, and the Postgres ``diagnosis_*`` tables, wiped by
``DiagnosisRepositoryPort.delete_user_data``. This module registers both
with the shared :class:`UserDataErasure` orchestrator so the fail-loud /
auditable erasure contract (a failed delete raises ``ErasureIncomplete`` rather
than being reported as a completed erasure) applies to the diagnosis delete.

An erasure reaches one worker, while another can be in a turn or an end of the user. The
Redis store therefore sets a marker for the user before it deletes anything, and every write
of any worker asks for it: Redis in the transaction of the write (``try_save_session``),
Postgres under a lock that the delete takes too (``save_completed_session``). A write that
comes before the marker is deleted, one that comes after it is refused.

A copy in the memory of another worker can outlive the marker. The store therefore also keeps
the time of the erasure, for much longer: whatever began before it is dropped when it is used.
"""
from __future__ import annotations

from collections.abc import Callable
from contextlib import AbstractAsyncContextManager, nullcontext
from datetime import datetime
from typing import TYPE_CHECKING, Any, NamedTuple
from uuid import UUID

from solace_infrastructure.gdpr import UserDataErasure

if TYPE_CHECKING:
    from ..infrastructure.repository import DiagnosisRepositoryPort

# So long is an erased user refused. It outlives an access token and every turn under way. It ends, because the direct
# delete route leaves the account alive.
ERASED_MARKER_TTL_SECONDS = 7200
# So long does the store know when a user was erased, which refuses nobody. A worker can hold a copy that it has not
# used since then.
ERASURE_TIME_TTL_SECONDS = 30 * 86400


class Erasure(NamedTuple):
    """What the store knows of the last erasure of a user."""
    refused_for: float  # the seconds for which the marker still refuses the user; 0 if it has expired
    before: datetime  # a session that started before this is one from before the erasure


# Registered store name for the diagnosis Postgres tables. All of them are
# removed by one repository call, so they are erased as a single named store.
DIAGNOSIS_POSTGRES_STORE = "diagnosis_postgres"
# The durable live-session Redis store (REV-16 / B2) holds special-category PHI
# (symptoms, differential, safety_flags) and must be erased too.
DIAGNOSIS_SESSION_STORE = "diagnosis_redis_session"


def build_user_data_erasure(
    repository: "DiagnosisRepositoryPort | None",
    session_store: Any = None,
    *,
    guard: Callable[[UUID], AbstractAsyncContextManager[None]] = lambda user_id: nullcontext(),
) -> UserDataErasure:
    """Build the diagnosis service's GDPR right-to-erasure orchestrator.

    Registers the stores that there are: the Redis live-session store (REV-16 / B2),
    whose blobs hold special-category PHI, and the diagnosis Postgres tables. Redis
    comes first, because its deleter sets the marker of the erasure. Each deleter runs
    inside ``guard(user_id)``, with which the service keeps its own copies away. The shared
    :class:`UserDataErasure` guarantees the fail-loud contract: if any delete
    fails, :meth:`UserDataErasure.erase` raises ``ErasureIncomplete`` carrying the
    partial report rather than reporting a completed erasure.
    """
    erasure = UserDataErasure()

    if session_store is not None:
        async def _delete_diagnosis_session(user_id: str) -> int:
            async with guard(UUID(str(user_id))):
                return int(await session_store.delete_user_data(UUID(str(user_id))))

        erasure.register(DIAGNOSIS_SESSION_STORE, _delete_diagnosis_session)

    if repository is None:
        return erasure

    async def _delete_diagnosis_postgres(user_id: str) -> int:
        # erase() normalizes user_id to a str before dispatch, but the
        # repository DELETEs bind it as the UUID $1 param (and the in-memory
        # fake keys on UUID), so restore the UUID the repo contract expects.
        async with guard(UUID(str(user_id))):
            deleted = await repository.delete_user_data(UUID(str(user_id)))
        return int(deleted)

    erasure.register(DIAGNOSIS_POSTGRES_STORE, _delete_diagnosis_postgres)
    return erasure
