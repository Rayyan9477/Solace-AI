"""WS-06.F3: a diagnosis page whose first publish failed or hung is tried again until the outbox takes it, and the reply
does not wait for that. Through the lifespan, on the real runtime object and its shutdown order.

The crisis text comes from the shared phrase set and is cited by item number only.
"""
from __future__ import annotations

import asyncio
import time
from contextlib import asynccontextmanager
from types import SimpleNamespace
from typing import Any
from uuid import UUID, uuid4

import fakeredis.aioredis
import pytest
from structlog.testing import capture_logs

from services.diagnosis_service.src import main as diagnosis_main
from services.diagnosis_service.src.infrastructure import event_bridge, postgres_repository
from services.diagnosis_service.src.schemas import DiagnosisPhase
from services.diagnosis_service.tests.fixtures import InMemoryDiagnosisRepository
from solace_clinical.phrases import load_phrase_set
from solace_events.errors import EventPublishError
from solace_infrastructure.gdpr.consumer import erasure_group_id
from solace_infrastructure.runtime.bootstrap import ServiceRuntime, stop_service_runtime
from solace_security.phi_codec import PHICodec

pytestmark = pytest.mark.asyncio

MARKER = "zqxmarker"
MESSAGE = f"{load_phrase_set().positive[95].text}. {MARKER}"  # HIGH
FAILED = ["crisis_event_publish_failed"]
GROUP = f"consumer:{erasure_group_id('diagnosis-service')}"


class _Plane:
    """The event plane of the runtime: fails ``failures`` publishes, lets ``hangs`` hang, and refuses all once stopped."""

    def __init__(self, *, failures: int = 0, hangs: int = 0, error: type[BaseException] = EventPublishError) -> None:
        self.failures, self.hangs, self.error = failures, hangs, error
        self.tries: list[Any] = []
        self.events: list[Any] = []
        self.stopped = False
        self.consumer = asyncio.create_task(asyncio.Event().wait())

    async def publish(self, event: Any, *, conn: Any = None) -> UUID:
        self.tries.append(event)
        if self.stopped:
            raise EventPublishError("stopped")
        if len(self.tries) <= self.hangs:
            await asyncio.Event().wait()
        if len(self.tries) <= self.failures:
            raise self.error(MARKER)
        self.events.append(event)
        return event.metadata.event_id

    def long_running_tasks(self) -> dict[str, Any]:
        return {GROUP: self.consumer}

    async def stop(self) -> None:
        self.stopped = True


@pytest.fixture
def serve(monkeypatch: pytest.MonkeyPatch) -> Any:
    """``serve(plane)`` runs the lifespan; the erasure consumer is registered, so the drain of the plane is as well."""
    monkeypatch.setattr(postgres_repository, "PostgresDiagnosisRepository", lambda codec: InMemoryDiagnosisRepository())
    monkeypatch.setattr(diagnosis_main, "register_user_erasure_consumer", lambda plane, **kwargs: None)
    monkeypatch.setenv("EVENTS_ENABLED", "true")

    async def bridge(**kwargs: Any) -> SimpleNamespace:
        async def stop() -> None: ...

        return SimpleNamespace(stop=stop)

    monkeypatch.setattr(event_bridge, "initialize_event_bridge", bridge)

    @asynccontextmanager
    async def run(plane: _Plane) -> Any:
        runtime = ServiceRuntime(diagnosis_main.SPEC)
        runtime.redis, runtime.pg_pool = fakeredis.aioredis.FakeRedis(decode_responses=True), object()
        runtime.event_plane, runtime.phi_codec = plane, PHICodec(
            active_key_id="test-k1", keys={"test-k1": bytes(range(32))}, search_salt=b"s" * 16, allow_plaintext=False)
        runtime.register_shutdown("event_plane", plane.stop)

        @asynccontextmanager
        async def service_runtime(app: Any, spec: Any) -> Any:
            try:
                yield runtime
            finally:
                await stop_service_runtime(runtime)

        monkeypatch.setattr(diagnosis_main, "service_runtime", service_runtime)
        app = SimpleNamespace(state=SimpleNamespace())
        async with diagnosis_main.lifespan(app):
            assert "event_plane_drain" in [name for name, _ in runtime._shutdown_closers]
            yield app.state.diagnosis_service

    return run


async def _assess(service: Any, user: UUID, session: UUID, turn: UUID) -> Any:
    return await service.assess(
        user_id=user, session_id=session, message=MESSAGE, conversation_history=[], existing_symptoms=[],
        current_phase=DiagnosisPhase.RAPPORT, current_differential=None, user_context={}, turn_id=turn)


async def _crisis_turn(service: Any) -> tuple[Any, UUID, UUID, float]:
    user, turn = uuid4(), uuid4()
    session = (await service.start_session(user, "assessment", {}, None)).session_id
    began = time.monotonic()
    return await _assess(service, user, session, turn), user, turn, time.monotonic() - began


async def _until(condition: Any, seconds: float) -> None:
    for _ in range(int(seconds / 0.02)):
        if condition():
            return
        await asyncio.sleep(0.02)
    pytest.fail("the condition did not come true in time")


def _named(logs: list[Any], name: str) -> list[Any]:
    return [entry for entry in logs if entry["event"] == name]


async def test_ws06_f3_two_failures_and_then_one_page_with_the_first_event_id(serve: Any) -> None:
    plane = _Plane(failures=2)
    with capture_logs() as logs:
        async with serve(plane) as service:
            result, user, turn, took = await _crisis_turn(service)
            assert result.degraded == FAILED and took < 1.0  # the page is not certain, and the reply does not wait
            await _until(lambda: plane.events, 10)
            await asyncio.sleep(1.2)  # another try would follow
    assert [event.metadata.event_id for event in plane.events] == [plane.tries[0].metadata.event_id]
    assert len(plane.tries) == 3 and all(tried is plane.tries[0] for tried in plane.tries)
    assert (plane.events[0].user_id, plane.events[0].metadata.correlation_id) == (user, turn)
    assert len(_named(logs, "diagnosis_crisis_event_publish_failed")) == 1
    [sent] = _named(logs, "diagnosis_crisis_event_emitted")
    assert sent["retried"] is True and sent["correlation_id"] == str(turn)
    assert MARKER not in str(logs)


async def test_ws06_f3_a_first_try_that_hangs_is_replaced_and_the_reply_keeps_its_limit(serve: Any) -> None:
    plane = _Plane(hangs=1)
    async with serve(plane) as service:
        result, _, _, took = await _crisis_turn(service)
        assert result.degraded == FAILED and 1.9 <= took < 3.0
        await _until(lambda: plane.events, 5)
    assert len(plane.events) == 1 and plane.events[0] is plane.tries[0]


@pytest.mark.parametrize("cancelled", ["the page task", "the publish, from inside"])
async def test_ws06_f3_a_first_try_that_is_cancelled_goes_to_the_retrier(serve: Any, cancelled: str) -> None:
    page_task = cancelled == "the page task"
    plane = _Plane(hangs=1) if page_task else _Plane(failures=1, error=asyncio.CancelledError)
    with capture_logs() as logs:
        async with serve(plane) as service:
            turn = asyncio.create_task(_crisis_turn(service))
            if page_task:
                await _until(lambda: plane.tries, 5)
                [page] = service._pages
                assert page.cancel()
            result, user, turn_id, took = await turn
            assert result.degraded == FAILED and took < 1.5  # by the cancellation, not by the limit of the first try
            await _until(lambda: plane.events, 5)
            await asyncio.sleep(1.2)  # another try would follow
    assert len(plane.tries) == 2 and len(plane.events) == 1 and plane.events[0] is plane.tries[0]
    assert (plane.events[0].user_id, plane.events[0].metadata.correlation_id) == (user, turn_id)
    [failed] = _named(logs, "diagnosis_crisis_event_publish_failed")
    assert failed["error_type"] == "CancelledError" and MARKER not in str(logs)


async def test_ws06_f3_a_page_that_the_outbox_takes_is_sent_once(serve: Any) -> None:
    plane = _Plane()
    async with serve(plane) as service:
        assert (await _crisis_turn(service))[0].degraded == []
        await asyncio.sleep(1.2)
    assert len(plane.tries) == 1


async def test_ws06_f3_the_stop_sends_the_waiting_page_before_the_plane_stops(serve: Any) -> None:
    plane = _Plane(failures=99)
    async with serve(plane) as service:
        await _crisis_turn(service)
        await _until(lambda: len(plane.tries) >= 2, 5)
        plane.failures = 0
    assert plane.stopped and len(plane.events) == 1 and plane.events[0] is plane.tries[0]


async def test_ws06_f3_a_stop_during_the_outage_names_the_page_that_is_lost(serve: Any) -> None:
    plane = _Plane(failures=999)
    with capture_logs() as logs:
        async with serve(plane) as service:
            _, user, turn, _ = await _crisis_turn(service)
    [lost] = _named(logs, "diagnosis_crisis_publish_retry_abandoned")
    assert (lost["log_level"], lost["correlation_id"], lost["user_id"], lost["event_id"]) == (
        "critical", str(turn), str(user), str(plane.tries[0].metadata.event_id))
    assert MARKER not in str(logs) and _named(logs, "runtime_shutdown_step_failed") == []


async def test_ws06_f3_the_stop_sends_a_page_whose_first_try_still_hangs(serve: Any) -> None:
    """The client went away meanwhile. The page gets the rest of its first try, and then the last attempt."""
    plane = _Plane(hangs=1)
    async with serve(plane) as service:
        turn = asyncio.create_task(_crisis_turn(service))
        await _until(lambda: plane.tries, 5)
        turn.cancel()
        await asyncio.wait({turn})
    assert len(plane.events) == 1 and plane.events[0] is plane.tries[0]
