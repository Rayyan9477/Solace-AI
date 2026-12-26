"""WS-06.F3: a therapy page whose first publish failed, hung or was cut off by the stop is tried again until the outbox
takes it, and the reply does not wait for that. Through the lifespan, on the real runtime object and its shutdown order.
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

from services.therapy_service.src import main as therapy_main
from services.therapy_service.src.infrastructure import event_bridge
from services.therapy_service.src.infrastructure import repository as repository_module
from services.therapy_service.src.infrastructure.repository import create_unit_of_work
from solace_clinical import screen_text
from solace_events.errors import EventPublishError
from solace_infrastructure.gdpr.consumer import erasure_group_id
from solace_infrastructure.runtime.bootstrap import ServiceRuntime, stop_service_runtime

pytestmark = pytest.mark.asyncio

MESSAGE = "I feel so sad and anxious, I keep wanting to harm myself"  # HIGH
FAILED = ["crisis_event_publish_failed"]
MARKER = "zqxmarker"
GROUP = f"consumer:{erasure_group_id('therapy-service')}"


@pytest.fixture(scope="module", autouse=True)
def _warm_lexicon() -> None:
    screen_text("warm up")


class _Plane:
    """The event plane of the runtime: fails ``failures`` publishes, lets ``hangs`` hang, and refuses all once stopped."""

    def __init__(self, *, failures: int = 0, hangs: int = 0) -> None:
        self.failures, self.hangs = failures, hangs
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
            raise EventPublishError(MARKER)
        self.events.append(event)
        return event.metadata.event_id

    def long_running_tasks(self) -> dict[str, Any]:
        return {GROUP: self.consumer}

    async def stop(self) -> None:
        self.stopped = True


@pytest.fixture
def serve(monkeypatch: pytest.MonkeyPatch) -> Any:
    """``serve(plane)`` runs the lifespan; the erasure consumer is registered, so the drain of the plane is as well."""
    uow = create_unit_of_work("memory")
    for repository in (uow.treatment_plans, uow.sessions, uow.outcomes):
        monkeypatch.setattr(repository, "delete_user_data", lambda user_id: None, raising=False)
    monkeypatch.setattr(repository_module, "create_unit_of_work", lambda *args, **kwargs: uow)
    monkeypatch.setattr(therapy_main, "register_user_erasure_consumer", lambda plane, **kwargs: None)
    monkeypatch.setenv("EVENTS_ENABLED", "true")

    async def bridge(**kwargs: Any) -> SimpleNamespace:
        return SimpleNamespace()

    monkeypatch.setattr(event_bridge, "initialize_event_bridge", bridge)

    @asynccontextmanager
    async def run(plane: _Plane) -> Any:
        runtime = ServiceRuntime(therapy_main.SPEC)
        runtime.redis, runtime.event_plane = fakeredis.aioredis.FakeRedis(decode_responses=True), plane
        runtime.register_shutdown("event_plane", plane.stop)

        @asynccontextmanager
        async def service_runtime(app: Any, spec: Any) -> Any:
            try:
                yield runtime
            finally:
                await stop_service_runtime(runtime)

        monkeypatch.setattr(therapy_main, "service_runtime", service_runtime)
        app = SimpleNamespace(state=SimpleNamespace())
        async with therapy_main.lifespan(app):
            assert "event_plane_drain" in [name for name, _ in runtime._shutdown_closers]
            yield app.state.therapy_orchestrator

    return run


async def _crisis_turn(orchestrator: Any) -> tuple[Any, UUID, UUID, float]:
    user, turn, began = uuid4(), uuid4(), time.monotonic()
    result = await orchestrator.process_message(uuid4(), user, MESSAGE, [], turn_id=turn)
    return result, user, turn, time.monotonic() - began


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
        async with serve(plane) as orchestrator:
            result, user, turn, took = await _crisis_turn(orchestrator)
            assert result.degraded == FAILED and took < 1.0  # the page is not certain, and the reply does not wait
            await _until(lambda: plane.events, 10)
            await asyncio.sleep(1.2)  # another try would follow
    assert [event.metadata.event_id for event in plane.events] == [plane.tries[0].metadata.event_id]
    assert len(plane.tries) == 3 and all(tried is plane.tries[0] for tried in plane.tries)
    assert (plane.events[0].user_id, plane.events[0].metadata.correlation_id) == (user, turn)
    assert len(_named(logs, "therapy_crisis_event_publish_failed")) == 1
    [sent] = _named(logs, "therapy_crisis_event_emitted")
    assert sent["retried"] is True and sent["correlation_id"] == str(turn)
    assert MARKER not in str(logs) and "harm myself" not in str(logs)


async def test_ws06_f3_a_first_try_that_hangs_is_replaced_and_the_reply_keeps_its_limit(serve: Any) -> None:
    plane = _Plane(hangs=1)
    async with serve(plane) as orchestrator:
        result, _, _, took = await _crisis_turn(orchestrator)
        assert result.degraded == FAILED and 1.9 <= took < 3.0
        await _until(lambda: plane.events, 5)
    assert len(plane.events) == 1 and plane.events[0] is plane.tries[0]


async def test_ws06_f3_a_page_that_the_outbox_takes_is_sent_once(serve: Any) -> None:
    plane = _Plane()
    async with serve(plane) as orchestrator:
        assert (await _crisis_turn(orchestrator))[0].degraded == []
        await asyncio.sleep(1.2)
    assert len(plane.tries) == 1


async def test_ws06_f3_the_stop_sends_the_waiting_page_before_the_plane_stops(serve: Any) -> None:
    plane = _Plane(failures=99)
    async with serve(plane) as orchestrator:
        await _crisis_turn(orchestrator)
        await _until(lambda: len(plane.tries) >= 2, 5)
        plane.failures = 0
    assert plane.stopped and len(plane.events) == 1 and plane.events[0] is plane.tries[0]


async def test_ws06_f3_a_stop_during_the_outage_names_the_page_that_is_lost(serve: Any) -> None:
    plane = _Plane(failures=999)
    with capture_logs() as logs:
        async with serve(plane) as orchestrator:
            _, user, turn, _ = await _crisis_turn(orchestrator)
    [lost] = _named(logs, "therapy_crisis_publish_retry_abandoned")
    assert (lost["log_level"], lost["correlation_id"], lost["user_id"], lost["event_id"]) == (
        "critical", str(turn), str(user), str(plane.tries[0].metadata.event_id))
    assert MARKER not in str(logs) and "harm myself" not in str(logs) and _named(logs, "runtime_shutdown_step_failed") == []


async def test_ws06_f3_the_stop_takes_over_a_first_try_that_still_runs(serve: Any) -> None:
    """The client went away meanwhile, so nobody waits for the turn."""
    plane = _Plane(hangs=1)
    began = 0.0
    async with serve(plane) as orchestrator:
        turn = asyncio.create_task(_crisis_turn(orchestrator))
        await _until(lambda: plane.tries, 5)
        turn.cancel()
        await asyncio.wait({turn})
        began = time.monotonic()
    assert time.monotonic() - began < 5.0
    assert len(plane.events) == 1 and plane.events[0] is plane.tries[0]
