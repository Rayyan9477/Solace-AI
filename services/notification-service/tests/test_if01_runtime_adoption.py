"""IF-01 adoption for notification-service (WS-13.2); MVP-155 lifespan coverage and the strict guard."""
from __future__ import annotations

import asyncio
from decimal import Decimal
from types import SimpleNamespace
from uuid import uuid4

import pytest
from fastapi.testclient import TestClient

import src.main as main


def test_if01_notification_spec_declares_every_flag_through_w5() -> None:
    spec = main.SPEC
    assert spec.service_name == "notification-service"
    assert (spec.uses_postgres, spec.uses_redis, spec.event_plane) == (True, True, "publish_consume")
    assert (spec.handles_phi, spec.audited, spec.rate_limited, spec.edge) == (False, True, True, False)  # WS-13.F11: the limiter


def test_if01_main_has_no_local_platform_boilerplate() -> None:
    for name in ("create_app", "get_notification_service", "_notification_service",
                 "_require_crisis_consumer_in_production"):
        assert not hasattr(main, name), name


def test_mvp_155_real_lifespan_serves_the_runtime_routes(monkeypatch) -> None:
    monkeypatch.setenv("EVENTS_ENABLED", "false")
    with TestClient(main.app) as client:
        assert client.get("/live").json() == {"status": "alive"}
        assert "checks" in client.get("/ready").json()
        assert client.get("/api/v1/notifications/health").status_code == 200
        assert main.app.state.notification_service.get_available_channels()


class _FakeRuntime:
    def __init__(self) -> None:
        self.calls: list[tuple[str, str]] = []
        self.checks: dict = {}
        self.closers: dict = {}

    def register_background_task(self, name, task) -> None:
        self.calls.append(("task", name))

    def register_shutdown(self, name, closer) -> None:
        self.calls.append(("shutdown", name))
        self.closers[name] = closer

    def register_readiness_check(self, name, check, *, critical=True) -> None:
        self.calls.append(("ready", name))
        self.checks[name] = (check, critical)


class _FakePlane:
    """The part of ``ServiceEventPlane`` the lifespan uses. ``enabled=False`` is ``EVENTS_ENABLED=false``."""

    def __init__(self, calls: list, *, enabled: bool = True) -> None:
        self._calls, self._enabled = calls, enabled
        self._tasks: dict[str, asyncio.Task] = {}

    def subscribe(self, topic, event_types, handler, *, group_id, max_attempts=5) -> None:
        self._calls.append(("subscribe", group_id))
        if self._enabled:
            self._tasks[group_id] = asyncio.create_task(asyncio.sleep(3600))

    def consumer_groups(self) -> tuple[str, ...]:
        return tuple(self._tasks)

    def long_running_tasks(self) -> dict[str, asyncio.Task]:
        return {"outbox_poller": None, **{f"consumer:{group}": task for group, task in self._tasks.items()}}

    async def stop(self) -> None:
        self._calls.append(("stop", "plane"))
        for task in self._tasks.values():
            task.cancel()


GROUP = "solace-group-notifications"


async def test_without_a_plane_nothing_is_subscribed_and_the_service_is_not_ready() -> None:
    runtime = _FakeRuntime()
    runtime.event_plane = None
    main._start_crisis_consumer(runtime, pager=object(), digest=object())
    assert runtime.calls == [("ready", "safety_consumer")]
    check, critical = runtime.checks["safety_consumer"]
    assert critical is True and (await check())[0] is False


async def test_a_disabled_plane_registers_no_task_and_is_not_ready() -> None:
    runtime = _FakeRuntime()
    runtime.event_plane = _FakePlane(runtime.calls, enabled=False)
    main._start_crisis_consumer(runtime, pager=object(), digest=object())
    assert runtime.calls == [("subscribe", GROUP), ("ready", "safety_consumer")]
    assert (await runtime.checks["safety_consumer"][0]())[0] is False


async def test_the_consumer_registers_its_task_then_the_planes_graceful_stop_then_readiness() -> None:
    """Closers run in reverse order: the plane must finish a page in hand before the runtime cancels the task."""
    runtime = _FakeRuntime()
    plane = runtime.event_plane = _FakePlane(runtime.calls)
    main._start_crisis_consumer(runtime, pager=object(), digest=object())
    try:
        assert runtime.calls == [("subscribe", GROUP), ("task", f"consumer:{GROUP}"), ("shutdown", "event_plane_drain"),
                                 ("ready", "safety_consumer")]
        check, critical = runtime.checks["safety_consumer"]
        assert critical is True and await check() == (True, "subscribed")
        assert runtime.closers["event_plane_drain"] == plane.stop
    finally:
        await plane.stop()


async def test_a_page_in_hand_is_finished_on_shutdown() -> None:
    """On the real runtime and a real plane: the graceful stop runs before any cancel."""
    from solace_events.schemas import CrisisDetectedEvent, CrisisLevel
    from solace_events.service_plane import ServiceEventPlane
    from solace_infrastructure.runtime.bootstrap import ServiceRuntime, stop_service_runtime

    started, finished = asyncio.Event(), []

    class _Pager:
        async def handle_detection(self, signal) -> None:
            started.set()
            await asyncio.sleep(0.3)
            finished.append(signal.user_id)

    runtime = ServiceRuntime(main.SPEC)
    plane = runtime.event_plane = ServiceEventPlane("notification-service-test", pool=None, strict=False, use_mock=True)
    await plane.start()
    runtime.register_shutdown("event_plane", plane.stop)
    main._start_crisis_consumer(runtime, pager=_Pager(), digest=SimpleNamespace(record=None))
    event = CrisisDetectedEvent(user_id=uuid4(), crisis_level=CrisisLevel.HIGH, trigger_indicators=["self_harm"], detection_layer=1,
                                confidence=Decimal("0.9"), escalation_action="page_on_call")
    group = plane._groups[GROUP]
    async with asyncio.timeout(5):
        while not group._consuming:
            await asyncio.sleep(0.01)
        group.consumer._consumer.add_message("solace.safety", 0, 0, event.to_dict())
        await started.wait()
    assert runtime.dead_background_task() is None
    await stop_service_runtime(runtime)
    assert finished == [event.user_id]


async def _boom(**_kwargs):
    raise ConnectionError("broker at kafka://secret-host:9092 unreachable")


async def test_event_bridge_failure_outside_strict_is_not_ready() -> None:
    runtime = _FakeRuntime()
    runtime.pg_pool = None
    assert await main._start_event_bridge(runtime, _boom) is None
    check, critical = runtime.checks["event_bridge"]
    assert critical is True and await check() == (False, "unavailable")


async def test_event_bridge_failure_in_strict_fails_boot(monkeypatch) -> None:
    monkeypatch.setenv("ENVIRONMENT", "production")
    runtime = _FakeRuntime()
    runtime.pg_pool = None
    with pytest.raises(ConnectionError):
        await main._start_event_bridge(runtime, _boom)
