"""REV-17: memory-service GDPR right-to-erasure wiring.

The memory service holds a user's PHI across three stores it owns:

  * ``memory_postgres`` — the ``memory_records`` / ``session_summaries`` /
    ``memory_user_profiles`` / ``therapeutic_events`` tables
    (:meth:`PostgresRepository.delete_user_data`, returns a 4-tuple of
    per-table row counts);
  * ``memory_weaviate`` — the vector collections
    (:meth:`WeaviateRepository.delete_user_data`, returns the vector count);
  * ``memory_redis`` — the working-memory / session / context caches
    (:meth:`RedisCache.delete_user_cache`, returns the key count).

This factory registers each store's existing durable delete with the shared,
fail-loud :class:`~solace_infrastructure.gdpr.UserDataErasure` orchestrator so
that a failed store delete is NEVER reported as a completed erasure. Both the
DELETE route (``MemoryService.delete_user_data``) and the ``user.deleted``
consumer (``MemoryService.build_erasure``) run it.
"""
from __future__ import annotations

from collections.abc import Awaitable, Callable, Iterable
from contextlib import AbstractAsyncContextManager, nullcontext
from typing import Any
from uuid import UUID

from solace_infrastructure.gdpr import UserDataErasure
from solace_infrastructure.gdpr.erasure import run_within

# Stable store names — asserted by tests and surfaced in the erasure audit event.
MEMORY_POSTGRES_STORE = "memory_postgres"
MEMORY_WEAVIATE_STORE = "memory_weaviate"
MEMORY_REDIS_STORE = "memory_redis"

# For the DELETE route, which has no budget of its own; the consumer cuts a store off earlier.
STORE_TIMEOUT_SECONDS = 20.0

Guard = Callable[[UUID], AbstractAsyncContextManager[None]]


class StoreNotStartedError(RuntimeError):
    """The service runs without this store, because it could not start: nothing in it can be erased."""


def build_user_data_erasure(
    *,
    postgres_repo: Any | None = None,
    weaviate_repo: Any | None = None,
    redis_cache: Any | None = None,
    not_started: Iterable[str] = (),
    guard: Guard | None = None,
) -> UserDataErasure:
    """Build a :class:`UserDataErasure` registering the memory service's stores.

    Only the stores actually supplied are registered — a service running without
    (say) Weaviate does not attest a Weaviate erasure it could not perform. A store
    named in ``not_started`` should be there but could not start. It can hold data of
    an earlier run, so its part always fails and the erasure stays incomplete. Each
    deleter receives the ``str`` user id from the orchestrator and adapts it to
    the ``UUID`` the underlying repositories expect, returning the number of rows
    / vectors / keys removed.

    Each deleter runs inside ``guard(user_id)``, when there is one. A store that is
    cut off lets go of the guard at once: the cleanup of a cancelled query can hang
    with its server, and would keep the next store from its turn.
    """
    erasure = UserDataErasure()

    def _register(name: str, delete: Callable[[UUID], Awaitable[int]]) -> None:
        async def _delete_store(user_id: str) -> int:
            uid = UUID(user_id)
            async with guard(uid) if guard is not None else nullcontext():
                return await run_within(delete(uid), STORE_TIMEOUT_SECONDS)

        erasure.register(name, _delete_store)

    async def _refuse(user_id: str) -> int:
        raise StoreNotStartedError("the store did not start with the service")

    for name in not_started:
        erasure.register(name, _refuse)

    if postgres_repo is not None:
        async def _delete_postgres(user_id: UUID) -> int:
            # delete_user_data -> (records, summaries, profiles, events)
            return int(sum(await postgres_repo.delete_user_data(user_id)))

        _register(MEMORY_POSTGRES_STORE, _delete_postgres)

    if weaviate_repo is not None:
        async def _delete_weaviate(user_id: UUID) -> int:
            return int(await weaviate_repo.delete_user_data(user_id))

        _register(MEMORY_WEAVIATE_STORE, _delete_weaviate)

    if redis_cache is not None:
        async def _delete_redis(user_id: UUID) -> int:
            return int(await redis_cache.delete_user_cache(user_id))

        _register(MEMORY_REDIS_STORE, _delete_redis)

    return erasure
