"""Test doubles for the IF-01 ServiceRuntime and its event plane (helper module, not collected)."""
from __future__ import annotations

from datetime import UTC, datetime
from types import SimpleNamespace
from typing import Any
from uuid import UUID

from solace_security.phi_codec import PHICodec


def fake_runtime(
    *,
    redis: Any = None,
    pg_pool: Any = None,
    event_plane: Any = None,
    phi_codec: Any = None,
    environment: str = "test",
) -> SimpleNamespace:
    """Stand-in for ``ServiceRuntime`` exposing the registration surface a composition uses."""
    readiness_checks: dict[str, tuple[Any, bool]] = {}
    shutdowns: dict[str, Any] = {}
    background_tasks: dict[str, Any] = {}

    def register_readiness_check(name: str, check: Any, *, critical: bool = True) -> None:
        readiness_checks[name] = (check, critical)

    def register_shutdown(name: str, closer: Any) -> None:
        shutdowns[name] = closer

    def register_background_task(name: str, task: Any) -> None:
        background_tasks[name] = task

    return SimpleNamespace(
        redis=redis,
        pg_pool=pg_pool,
        event_plane=event_plane,
        phi_codec=phi_codec,
        spec=SimpleNamespace(environment=environment, service_name="therapy-service"),
        readiness_checks=readiness_checks,
        shutdowns=shutdowns,
        background_tasks=background_tasks,
        register_readiness_check=register_readiness_check,
        register_shutdown=register_shutdown,
        register_background_task=register_background_task,
    )


def synthetic_codec() -> PHICodec:
    """The codec that a strict composition needs, with a synthetic key."""
    return PHICodec(active_key_id="test-k1", keys={"test-k1": b"\x01" * 32}, search_salt=b"s" * 16, allow_plaintext=False)


async def end_erasure_lock(user_id: UUID, *workers: Any, store: Any = None) -> None:
    """The time in which an erased user is refused is over, in each of the ``workers`` and in Redis (``store``)."""
    over = datetime.now(UTC)
    for worker in workers:
        if user_id in worker._erased_users:
            worker._erased_users[user_id] = over
        store = store or worker._session_store
    if store is not None:
        from services.therapy_service.src.infrastructure.redis_session_repository import marker_key
        await store._client.set(marker_key("erasure", user_id), over.isoformat(), xx=True, keepttl=True)


class CapturingPublisher:
    """Stand-in for ``ServiceEventPlane``: keeps the published events, or raises ``fail`` on every publish. It consumes
    nothing."""

    def __init__(self, fail: Exception | None = None) -> None:
        self.events: list[Any] = []
        self._fail = fail

    async def publish(self, event: Any, *, conn: Any = None) -> UUID:
        if self._fail is not None:
            raise self._fail
        self.events.append(event)
        return event.metadata.event_id

    def subscribe(self, *args: Any, **kwargs: Any) -> None:
        pass

    def long_running_tasks(self) -> dict[str, Any]:
        return {}


class AnsweringLLM:
    """Stand-in for ``UnifiedLLMClient`` that always answers, so a turn is not degraded for lack of an LLM."""

    is_available = True

    async def generate(self, **kwargs: Any) -> str:
        return "a reply"
