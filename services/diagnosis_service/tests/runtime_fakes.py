"""Test doubles for the IF-01 ServiceRuntime, the event plane and the event dispatcher (helper module, not collected)."""
from __future__ import annotations

from decimal import Decimal
from types import SimpleNamespace
from typing import Any
from uuid import UUID

from services.diagnosis_service.src.domain.confidence import CalibrationResult, ConfidenceCalibrator, confidence_tier


class ShowingCalibrator(ConfidenceCalibrator):
    """The real calibrator, lifted so far that no hypothesis is withheld (MVP-130), not even with the whole penalty of the
    advocate. For the tests that need hypotheses and are not about how certain they are."""

    async def calibrate(self, hypothesis: Any, symptoms: Any, context: Any) -> CalibrationResult:
        result = await super().calibrate(hypothesis, symptoms, context)
        result.calibrated_confidence = Decimal("0.6") + result.calibrated_confidence * Decimal("0.3")
        result.confidence_level = confidence_tier(result.calibrated_confidence)
        return result


class CapturingPublisher:
    """Stand-in for ``ServiceEventPlane``: keeps the published events, or raises ``fail`` on every publish. It consumes
    nothing."""

    def __init__(self, fail: BaseException | None = None) -> None:
        self.events: list[Any] = []
        self.conns: list[Any] = []
        self._fail = fail

    async def publish(self, event: Any, *, conn: Any = None) -> UUID:
        if self._fail is not None:
            raise self._fail
        self.events.append(event)
        self.conns.append(conn)
        return event.metadata.event_id

    def subscribe(self, *args: Any, **kwargs: Any) -> None:
        pass

    def long_running_tasks(self) -> dict[str, Any]:
        return {}


class CapturingDispatcher:
    """Stand-in for ``EventDispatcher``: keeps the dispatched events."""

    def __init__(self) -> None:
        self.events: list[Any] = []

    async def dispatch(self, event: Any) -> None:
        self.events.append(event)

    def purge_user(self, user_id: UUID, before: Any = None) -> int:
        """Forgets nothing: a test asks what was dispatched."""
        return 0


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
        spec=SimpleNamespace(environment=environment, service_name="diagnosis-service"),
        readiness_checks=readiness_checks,
        shutdowns=shutdowns,
        background_tasks=background_tasks,
        register_readiness_check=register_readiness_check,
        register_shutdown=register_shutdown,
        register_background_task=register_background_task,
    )
