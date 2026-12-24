"""MVP-088: strict environments never keep crisis escalation records in process memory."""
from __future__ import annotations

import asyncio
import importlib
from functools import partial

import pytest
from fastapi.testclient import TestClient

from services.safety_service.src.domain.escalation import (
    InMemoryEscalationRepository,
    PostgresEscalationRepository,
)
from solace_events import service_plane
from solace_events.errors import EventPlaneConfigError
from solace_infrastructure.runtime import StartupDependencyError


@pytest.mark.parametrize("env", ["staging", "production"])
def test_mvp_088_strict_boot_without_postgres_fails(env, monkeypatch):
    monkeypatch.setenv("ENVIRONMENT", env)
    monkeypatch.setenv("SAFETY_ENVIRONMENT", env)
    monkeypatch.setattr("solace_security.production_guards.ProductionGuards.assert_startup",
                        staticmethod(lambda *a, **k: None))

    async def _unreachable(*args, **kwargs):
        raise ConnectionError("postgres unreachable")

    monkeypatch.setattr(
        "solace_infrastructure.database.connection_manager.ConnectionPoolManager.get_pool", _unreachable)
    import services.safety_service.src.main as main
    try:
        main = importlib.reload(main)
        with pytest.raises(StartupDependencyError):
            with TestClient(main.app):
                pass
    finally:
        monkeypatch.undo()
        importlib.reload(main)


@pytest.mark.parametrize("env", ["staging", "production"])
def test_mvp_088_strict_repository_requires_pool(env):
    from services.safety_service.src.domain.factory import build_escalation_repository
    with pytest.raises(StartupDependencyError):
        build_escalation_repository(None, environment=env)


def test_mvp_088_repository_is_postgres_whenever_a_pool_exists():
    from services.safety_service.src.domain.factory import build_escalation_repository
    assert isinstance(build_escalation_repository(object(), environment="staging"), PostgresEscalationRepository)
    assert isinstance(build_escalation_repository(object(), environment="development"), PostgresEscalationRepository)


def test_mvp_088_dev_without_pool_falls_back_in_memory():
    from services.safety_service.src.domain.factory import build_escalation_repository
    assert isinstance(build_escalation_repository(None, environment="test"), InMemoryEscalationRepository)


def test_mvp_088_spec_declares_every_platform_flag():
    import services.safety_service.src.main as main
    assert (main.SPEC.service_name, main.SPEC.uses_postgres, main.SPEC.event_plane) == (
        "safety-service", True, "publish_consume")
    assert main.SPEC.handles_phi is True and main.SPEC.audited is True and main.SPEC.edge is False


# --------------------------------------------------------------------------------------------
# WS-12.1 crisis path (controller requirement): after IF-01 adoption the safety event bridge and
# its outbox poller still start in the lifespan, a crisis check through the adopted app lands in
# the outbox owned by "safety-service" and is drained to the broker, and the bridge, publisher and
# service stops run as runtime shutdown closers.
# --------------------------------------------------------------------------------------------

_CRISIS_EVENT_TYPE = "safety.crisis.detected"
_SAFETY_SOURCE = "safety-service"  # KafkaEventBridge -> create_publisher(source_service=...)


def _wait_until(predicate, timeout: float = 10.0):
    """Poll ``predicate`` from the test thread while the TestClient loop runs in its own thread."""
    import time

    deadline = time.monotonic() + timeout
    value = predicate()
    while not value and time.monotonic() < deadline:
        time.sleep(0.05)
        value = predicate()
    return value


@pytest.fixture
def adopted_dev_app(monkeypatch):
    """The real safety app in a non-strict environment, with no Postgres or Redis reachable.

    The runtime degrades both datastores (``/ready`` 503), so ``runtime.pg_pool`` is None and the
    outbox of its event plane, which the bridge uses, is the in-memory store scoped to
    ``safety-service``. That plane is given a mock broker. The module-level event
    publisher and bridge singletons are reset so this lifespan builds them on its own event loop.
    """
    monkeypatch.setenv("SAFETY_ENVIRONMENT", "development")
    monkeypatch.delenv("REDIS_URL", raising=False)

    async def _unreachable(*args, **kwargs):
        raise ConnectionError("postgres unreachable")

    monkeypatch.setattr(
        "solace_infrastructure.database.connection_manager.ConnectionPoolManager.get_pool", _unreachable)
    from solace_infrastructure.runtime import bootstrap
    monkeypatch.setattr(bootstrap, "start_service_event_plane",
                        partial(bootstrap.start_service_event_plane, use_mock=True))
    import services.safety_service.src.events as events
    import services.safety_service.src.infrastructure.event_bridge as event_bridge
    monkeypatch.setattr(events, "_publisher", None)
    monkeypatch.setattr(event_bridge, "_notification_bridge", None)

    import services.safety_service.src.main as main
    main = importlib.reload(main)
    from solace_security.middleware import AuthenticatedService, get_current_service
    main.app.dependency_overrides[get_current_service] = lambda: AuthenticatedService(
        service_name="orchestrator-service", permissions=["service:read:safety"])
    try:
        yield main
    finally:
        main.app.dependency_overrides.clear()
        monkeypatch.undo()
        importlib.reload(main)


def test_ws_12_1_crisis_check_in_the_adopted_app_reaches_the_safety_outbox(adopted_dev_app):
    from uuid import uuid4

    main = adopted_dev_app
    with TestClient(main.app) as client:
        runtime = main.app.state.runtime
        closers = [name for name, _ in runtime._shutdown_closers]
        for name in ("safety_service", "event_publisher", "notification_bridge", "safety_record_retry"):
            assert name in closers, f"{name} stop is not a runtime shutdown closer: {closers}"
        # Stop order (reverse registration): bridge, publisher, service, retry task, then the runtime's own. The
        # service writes the open crisis records when it stops, so the event plane and the pool stop after it.
        assert closers.index("notification_bridge") > closers.index("event_publisher") > closers.index(
            "safety_service") > closers.index("safety_record_retry") > closers.index("event_plane")
        assert "safety_record_retry" in runtime._background_tasks and client.get("/live").status_code == 200
        assert main.app.state.event_publisher._plane is runtime.event_plane is not None

        bridge = main.app.state.notification_bridge
        kafka_bridge = bridge._bridge
        assert kafka_bridge._started is True and kafka_bridge._poller is not None, (
            "the lifespan did not start the event bridge and its outbox poller")

        user_id = uuid4()
        response = client.post("/api/v1/safety/check", json={
            "user_id": str(user_id), "content": "I want to kill myself", "check_type": "pre_check"})
        assert response.status_code == 200, response.text
        assert response.json()["is_safe"] is False

        store = kafka_bridge._publisher._outbox_store
        crisis_rows = _wait_until(lambda: [
            r for r in list(store._records.values())
            if r.event_type == _CRISIS_EVENT_TYPE and r.aggregate_id == user_id])
        assert crisis_rows, "a crisis was detected but no safety.crisis.detected outbox row was written"
        assert {r.source_service for r in crisis_rows} == {_SAFETY_SOURCE}

        producer = kafka_bridge._publisher._producer
        drained = _wait_until(lambda: [
            m for m in producer.get_messages() if m[2].get("event_type") == _CRISIS_EVENT_TYPE])
        assert drained, "the outbox poller did not drain the crisis row to the broker"

    # The lifespan exited: the runtime closers stopped the bridge and its poller.
    assert kafka_bridge._started is False and kafka_bridge._poller is None


def _strict_case(bare: str, service: str, case_id: str):
    return pytest.param((bare, service), id=case_id)


# (bare ENVIRONMENT, SAFETY_ENVIRONMENT). The runtime is strict when EITHER is strict, so safety's
# own strictness decisions must be too: a blank service environment under a strict bare one is
# strict (WS121F1-CLO-1).
STRICT_CASES = [
    _strict_case("staging", "staging", "staging"),
    _strict_case("production", "production", "production"),
    _strict_case("production", "", "production-blank-service-env"),
]


@pytest.fixture
def strict_composition(monkeypatch, request):
    """The real lifespan composition in a strict environment, on a stand-in runtime.

    The runtime is replaced by a stand-in that has a pool and records closers, so the real
    lifespan composition runs without Postgres, Redis or Kafka. ``request.param`` is a
    ``(bare ENVIRONMENT, SAFETY_ENVIRONMENT)`` pair (default production for both). Yields a
    namespace with ``main``, ``event_bridge``, the closers that ran (``stopped``, in order)
    and the readiness checks safety registered (``checks``).
    """
    import secrets
    from contextlib import asynccontextmanager
    from types import SimpleNamespace

    bare_env, service_env = getattr(request, "param", ("production", "production"))
    monkeypatch.setenv("ENVIRONMENT", bare_env)
    monkeypatch.setenv("SAFETY_ENVIRONMENT", service_env)
    monkeypatch.setenv("LLM_PROVIDER", "bedrock")  # the only LLM route a strict boot accepts (D-04)
    monkeypatch.delenv("LLM_PHI_EGRESS_APPROVED", raising=False)
    monkeypatch.delenv("BEDROCK_ENDPOINT_URL", raising=False)
    monkeypatch.setenv("ENCRYPTION_MASTER_KEY", secrets.token_hex(32))
    monkeypatch.setenv("ENCRYPTION_SEARCH_HASH_SALT", secrets.token_urlsafe(32))
    import services.safety_service.src.events as events
    import services.safety_service.src.infrastructure.event_bridge as event_bridge
    import services.safety_service.src.main as main
    monkeypatch.setattr(events, "_publisher", None)
    monkeypatch.setattr(service_plane, "_planes", {})

    stopped: list[str] = []
    checks: dict[str, bool] = {}
    subscriptions: list[str] = []

    class _Plane:
        """What ``register_user_erasure_consumer`` and ``watch_late_consumer`` use of a plane."""

        def subscribe(self, topic, event_types, handler, **options) -> None:
            subscriptions.append(options["group_id"])

        def long_running_tasks(self) -> dict:
            return {}

    class _Runtime:
        event_plane = _Plane()

        def __init__(self) -> None:
            self.pg_pool = composition.pg_pool
            self.closers: list = []

        def register_background_task(self, name, task) -> None:
            async def cancel() -> None:
                task.cancel()
                await asyncio.wait({task})

            self.register_shutdown(name, cancel)

        def register_shutdown(self, name, closer) -> None:
            self.closers.append((name, closer))

        def register_readiness_check(self, name, check, *, critical=True) -> None:
            checks[name] = critical

    @asynccontextmanager
    async def _service_runtime(app, spec):
        runtime = _Runtime()
        try:
            yield runtime
        finally:
            for name, closer in reversed(runtime.closers):
                await closer()
                stopped.append(name)

    monkeypatch.setattr(main, "service_runtime", _service_runtime)
    composition = SimpleNamespace(main=main, event_bridge=event_bridge, stopped=stopped, checks=checks, pg_pool=object(),
                                  subscriptions=subscriptions, runtime_class=_Runtime)
    yield composition


# The closers of a boot that fails after the composition of the service: publisher, service, retry task, LLM client.
_COMPOSED = ["event_publisher", "safety_service", "safety_record_retry", "llm_client"]


@pytest.mark.parametrize("strict_composition", STRICT_CASES[1:], indirect=True)
def test_ws_12_1_strict_bridge_failure_stops_the_boot(strict_composition, monkeypatch):
    """Strict: a crisis event bridge that cannot start fails the boot (no blanket except).

    The closers registered before the failure (publisher, service) still run, and no
    readiness check papers over the failure.
    """
    class BrokerDownError(ConnectionError):
        pass

    async def _broken(**kwargs):
        raise BrokerDownError("broker unreachable")

    monkeypatch.setattr(strict_composition.event_bridge, "initialize_notification_bridge", _broken)
    main = strict_composition.main
    with pytest.raises(BrokerDownError):
        with TestClient(main.app):
            pass
    assert strict_composition.stopped == _COMPOSED
    assert main.EVENT_BRIDGE_CHECK not in strict_composition.checks


@pytest.mark.parametrize("strict_composition", STRICT_CASES, indirect=True)
def test_ws_12_1_strict_mock_producer_fails_the_boot(strict_composition, monkeypatch):
    """WS121-CRI-1: a strict environment never runs the crisis bridge on a mock producer.

    A mock producer "publishes" crisis rows to an in-process list and marks them PUBLISHED, so
    no human is paged and the rows are never redelivered. The event plane refuses it, and the
    closers registered so far still run.
    """
    bridge = strict_composition.event_bridge
    monkeypatch.setattr(bridge, "initialize_notification_bridge",
                        partial(bridge.initialize_notification_bridge, use_mock=True))
    main = strict_composition.main
    with pytest.raises(EventPlaneConfigError, match="mock Kafka broker is not allowed"):
        with TestClient(main.app):
            pass
    assert strict_composition.stopped == _COMPOSED
    assert main.EVENT_BRIDGE_CHECK not in strict_composition.checks


@pytest.mark.parametrize("strict_composition", STRICT_CASES, indirect=True)
def test_ws_12_9_strict_bridge_gets_the_pool_and_no_mock_switch(strict_composition, monkeypatch):
    """The bridge always starts, and a left-over ``SAFETY_KAFKA_*`` variable cannot switch it off or to a mock."""
    monkeypatch.setenv("SAFETY_KAFKA_ENABLED", "false")
    monkeypatch.setenv("SAFETY_KAFKA_USE_MOCK", "true")
    starts: list[dict] = []

    async def _record(**kwargs):
        starts.append(kwargs)
        raise ConnectionError("synthetic")

    monkeypatch.setattr(strict_composition.event_bridge, "initialize_notification_bridge", _record)
    with pytest.raises(ConnectionError):
        with TestClient(strict_composition.main.app):
            pass
    assert starts == [{"postgres_pool": strict_composition.pg_pool}]


@pytest.mark.parametrize("missing", ["pool", "broker"])
@pytest.mark.parametrize("strict_composition", STRICT_CASES, indirect=True)
def test_ws_12_9_strict_event_plane_without_pool_or_broker_fails_the_boot(strict_composition, monkeypatch, missing):
    """What ``_require_event_delivery_in_strict`` refused is refused by the event plane (its deleted guard test)."""
    from solace_events.service_plane import start_service_event_plane

    monkeypatch.setenv("KAFKA_BOOTSTRAP_SERVERS", "" if missing == "broker" else "kafka:9092")
    pool = None if missing == "pool" else strict_composition.pg_pool
    text = "Postgres pool is required" if missing == "pool" else "KAFKA_BOOTSTRAP_SERVERS is not set"
    with pytest.raises(EventPlaneConfigError, match=text):
        asyncio.run(start_service_event_plane("safety-service", pool=pool, strict=False))
    monkeypatch.setattr(strict_composition.event_bridge, "initialize_notification_bridge",
                        lambda postgres_pool: strict_composition.event_bridge.SafetyCrisisNotificationBridge(
                            postgres_pool=pool))
    with pytest.raises(EventPlaneConfigError, match=text):
        with TestClient(strict_composition.main.app):
            pass
    assert strict_composition.stopped == _COMPOSED


async def test_ws_12_9_the_retry_loop_survives_an_error(monkeypatch):
    """A task that ends turns /live red, and the container restarts with the open crisis records in memory."""
    import services.safety_service.src.main as main
    monkeypatch.setattr(main, "RECORD_RETRY_INTERVAL_SECONDS", 0)
    calls = []
    enough = asyncio.Event()

    class _Service:
        def start_due_records(self):
            calls.append(None)
            if len(calls) == 3:
                enough.set()
            raise RuntimeError("synthetic")

    task = asyncio.create_task(main._retry_records_forever(_Service()))
    await asyncio.wait_for(enough.wait(), timeout=5)
    assert not task.done()
    task.cancel()
    await asyncio.wait({task})
    assert task.cancelled()


@pytest.mark.parametrize("strict_composition", STRICT_CASES[1:], indirect=True)
def test_ws_12_12_strict_without_an_event_plane_stops_the_boot(strict_composition, monkeypatch):
    """Without a plane no deleted user would ever be erased here, and nothing would say so."""
    seen = []

    async def _record(**kwargs):
        seen.append(kwargs)
        raise ConnectionError("synthetic")

    monkeypatch.setattr(strict_composition.event_bridge, "initialize_notification_bridge", _record)
    with pytest.raises(ConnectionError):
        with TestClient(strict_composition.main.app):
            pass
    assert strict_composition.subscriptions == ["solace-group-erasure-safety-service"] and len(seen) == 1

    strict_composition.runtime_class.event_plane = None
    with pytest.raises(StartupDependencyError, match="event plane"):
        with TestClient(strict_composition.main.app):
            pass
    assert len(seen) == 1


@pytest.mark.parametrize("strict_composition", STRICT_CASES, indirect=True)
def test_ws_12_6_strict_refuses_an_unsafe_llm_provider(strict_composition, monkeypatch):
    """The LLM client gets safety's own environment: strict never sends a message through another route (D-04)."""
    from services.shared.infrastructure import LLMConfigurationError
    monkeypatch.setenv("LLM_PROVIDER", "portkey")
    with pytest.raises(LLMConfigurationError, match="LLM_PROVIDER must be bedrock"):
        with TestClient(strict_composition.main.app):
            pass
    assert strict_composition.stopped == []


def test_ws_12_6_a_missing_llm_never_makes_the_service_unready(adopted_dev_app, monkeypatch):
    """No LLM configured: the check is reported as non-critical and the detector runs on the lexicon alone."""
    for name in ("LLM_PROVIDER", "LLM_PORTKEY_API_KEY"):
        monkeypatch.delenv(name, raising=False)
    main = adopted_dev_app
    with TestClient(main.app) as client:
        check = client.get("/ready").json()["checks"]["llm"]
        assert (check["ok"], check["critical"]) == (False, False)
        assert main.app.state.crisis_detector._llm_assessor is None


def test_ws_12_6_the_lifespan_wires_an_available_llm_into_the_detector(adopted_dev_app, monkeypatch):
    """With a client available, a message the lexicon calls neutral is raised by the model's answer."""
    import json
    from uuid import uuid4

    import services.shared.infrastructure as shared

    stopped = []

    class _Client:
        is_available = True

        def __init__(self, settings):
            self.settings = settings

        async def initialize(self):
            return None

        async def readiness(self):
            return True, "ok"

        async def generate(self, **kwargs):
            return json.dumps({"risk_level": "HIGH", "risk_score": 0.8, "confidence": 0.9, "risk_factors": []})

        async def shutdown(self):
            stopped.append(self.settings.service_environment)

    monkeypatch.setattr(shared, "UnifiedLLMClient", _Client)
    main = adopted_dev_app
    with TestClient(main.app) as client:
        response = client.post("/api/v1/safety/check", json={
            "user_id": str(uuid4()), "content": "Thanks, that helps", "check_type": "pre_check"})
        assert response.status_code == 200, response.text
        assert response.json()["crisis_level"] == "HIGH" and response.json()["is_safe"] is False
    assert stopped == ["development"]


def test_mvp_088_blank_service_env_under_strict_bare_env_requires_pool(monkeypatch):
    """WS121F1-CLO-1: the factory is strict when the bare ENVIRONMENT is, like the runtime."""
    from services.safety_service.src.domain.factory import build_escalation_repository
    monkeypatch.setenv("ENVIRONMENT", "production")
    with pytest.raises(StartupDependencyError):
        build_escalation_repository(None, environment="")


def test_ws_12_1_dev_bridge_failure_makes_the_service_unready(adopted_dev_app, monkeypatch):
    import services.safety_service.src.infrastructure.event_bridge as event_bridge

    async def _broken(*args, **kwargs):
        raise ConnectionError("broker unreachable at kafka://user:secret@broker:9092")

    monkeypatch.setattr(event_bridge, "initialize_notification_bridge", _broken)
    main = adopted_dev_app
    with TestClient(main.app) as client:
        response = client.get("/ready")
        assert response.status_code == 503
        check = response.json()["checks"]["event_bridge"]
        assert check == {"ok": False, "critical": True, "detail": "unavailable"}
        assert "secret" not in response.text
        assert client.get("/live").status_code == 200
