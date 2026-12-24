"""Test doubles for the IF-01 ServiceRuntime and its event plane (helper module, not collected)."""
from __future__ import annotations

from types import SimpleNamespace
from typing import Any
from uuid import UUID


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

    def register_readiness_check(name: str, check: Any, *, critical: bool = True) -> None:
        readiness_checks[name] = (check, critical)

    def register_shutdown(name: str, closer: Any) -> None:
        shutdowns[name] = closer

    return SimpleNamespace(
        redis=redis,
        pg_pool=pg_pool,
        event_plane=event_plane,
        phi_codec=phi_codec,
        spec=SimpleNamespace(environment=environment, service_name="therapy-service"),
        readiness_checks=readiness_checks,
        shutdowns=shutdowns,
        register_readiness_check=register_readiness_check,
        register_shutdown=register_shutdown,
    )


class CapturingPublisher:
    """Stand-in for ``ServiceEventPlane.publish``: keeps the events, or raises ``fail`` on every publish."""

    def __init__(self, fail: Exception | None = None) -> None:
        self.events: list[Any] = []
        self._fail = fail

    async def publish(self, event: Any, *, conn: Any = None) -> UUID:
        if self._fail is not None:
            raise self._fail
        self.events.append(event)
        return event.metadata.event_id


class AnsweringLLM:
    """Stand-in for ``UnifiedLLMClient`` that always answers, so a turn is not degraded for lack of an LLM."""

    is_available = True

    async def generate(self, **kwargs: Any) -> str:
        return "a reply"
