"""MVP-107 / MVP-328: user-service runs on the IF-01 runtime; strict boots never fall back to in-memory identity stores."""
from __future__ import annotations

import asyncio
import dataclasses
import pathlib
from datetime import datetime, timezone
from uuid import uuid4

import fakeredis.aioredis
import pytest
import structlog
from fastapi import FastAPI

from solace_infrastructure.runtime import StartupDependencyError, create_service_app
from solace_security import service_auth
import src.main as main
from src.config import ServiceConfig, UserServiceSettings
from src.events import UserDeletedEvent, to_kafka_event
from runtime_fakes import fake_runtime

MAIN_SRC = pathlib.Path(main.__file__).read_text(encoding="utf-8")


def test_mvp_107_spec_declares_every_platform_dependency() -> None:
    spec = main.SPEC
    assert spec.service_name == "user-service" and spec.event_plane == "publish_consume"
    assert (spec.uses_postgres, spec.uses_redis, spec.handles_phi, spec.audited, spec.rate_limited, spec.edge) == (
        True, True, True, True, True, True)
    assert spec.docs_enabled is None


def test_mvp_107_main_builds_no_private_datastore_clients_or_handlers() -> None:
    for needle in ("PostgresClient", "aioredis.from_url", "ProductionGuards", "structlog.configure(",
                   "exception_handler", "USER_DB_"):
        assert needle not in MAIN_SRC, needle


def test_mvp_107_settings_no_longer_carry_private_datastores() -> None:
    assert not {"database", "redis"} & set(UserServiceSettings.model_fields)
    assert ServiceConfig(env="test").env == "test"


@pytest.mark.asyncio
async def test_mvp_107_strict_boot_without_redis_is_fatal() -> None:
    with pytest.raises(StartupDependencyError):
        await main.build_user_service_state(fake_runtime(redis=None, environment="production"), FastAPI())


@pytest.mark.asyncio
async def test_mvp_107_one_runtime_redis_client_backs_blacklist_and_sessions() -> None:
    client = fakeredis.aioredis.FakeRedis(decode_responses=True)
    state = await main.build_user_service_state(fake_runtime(redis=client), FastAPI())
    assert state.jwt_service._blacklist._redis is client
    assert state.session_manager._redis is client


@pytest.mark.asyncio
async def test_mvp_107_dev_without_redis_warns_and_uses_memory() -> None:
    with structlog.testing.capture_logs() as logs:
        state = await main.build_user_service_state(fake_runtime(redis=None, environment="development"), FastAPI())
    assert type(state.session_manager).__name__ == "SessionManager"
    assert any(e["event"] == "identity_redis_unavailable" and e["log_level"] == "warning" for e in logs)


def test_mvp_328_status_is_gone_and_docs_follow_the_runtime(monkeypatch: pytest.MonkeyPatch) -> None:
    # An edge service in strict needs an explicit CORS origin list (IF-01) before the app exists.
    monkeypatch.setenv("CORS_ALLOWED_ORIGINS", "https://app.example.test")
    monkeypatch.setenv("REDIS_URL", "redis://:synthetic@redis:6379/0")  # and a shared rate-limit store (WS-04.6)
    paths = {getattr(r, "path", None) for r in main.app.routes}
    assert "/status" not in paths
    assert {"/live", "/ready", "/health", "/metrics", "/.well-known/jwks.json"} <= paths
    strict = create_service_app(dataclasses.replace(main.SPEC, environment="production"),
                                lifespan=main.lifespan, routers=main.ROUTERS, title="probe")
    assert not {"/docs", "/redoc", "/openapi.json", "/status"} & {getattr(r, "path", None) for r in strict.routes}


def test_mvp_107_domain_events_map_to_the_canonical_schema() -> None:
    from solace_events.schemas import UserDeletedKafkaEvent

    event = to_kafka_event(UserDeletedEvent(aggregate_id=uuid4(), deleted_at=datetime.now(timezone.utc),
                                            reason="user_request"))
    assert isinstance(event, UserDeletedKafkaEvent)


def _lifespan_on_fake_runtime(monkeypatch: pytest.MonkeyPatch, runtime, bridge_error: Exception) -> None:
    """Run main.lifespan on ``runtime`` with an event bridge whose start raises ``bridge_error``."""
    from contextlib import asynccontextmanager

    import src.infrastructure.event_bridge as event_bridge

    @asynccontextmanager
    async def _fake_service_runtime(app, spec):
        yield runtime

    async def _failing_bridge(**_kwargs):
        raise bridge_error

    monkeypatch.setattr(main, "service_runtime", _fake_service_runtime)
    monkeypatch.setattr(event_bridge, "initialize_event_bridge", _failing_bridge)


@pytest.mark.asyncio
async def test_mvp_107_strict_event_bridge_failure_stops_startup(monkeypatch: pytest.MonkeyPatch) -> None:
    client = fakeredis.aioredis.FakeRedis(decode_responses=True)
    # What a strict composition needs before it reaches the bridge (WS-14.6).
    monkeypatch.setattr(service_auth, "_service_token_manager", None)
    monkeypatch.setenv("USER_SERVICE_FRONTEND_URL", "https://app.example.test")
    monkeypatch.setenv("AUTH_SECRET_KEY", "synthetic-signing-key-for-tests-0123456789")
    monkeypatch.setattr(main, "SPEC", dataclasses.replace(main.SPEC, environment="production"))
    _lifespan_on_fake_runtime(monkeypatch, fake_runtime(redis=client, pg_pool=object(), environment="production"),
                              ConnectionError("broker down"))
    with pytest.raises(ConnectionError):
        async with main.lifespan(FastAPI()):
            pytest.fail("a strict boot must not serve without the user event bridge")


@pytest.mark.asyncio
async def test_mvp_107_dev_event_bridge_failure_boots_not_ready(monkeypatch: pytest.MonkeyPatch) -> None:
    runtime = fake_runtime(redis=None, environment="development")
    _lifespan_on_fake_runtime(monkeypatch, runtime, ConnectionError("broker down"))
    async with main.lifespan(FastAPI()):
        check, critical = runtime.readiness_checks["event_bridge"]
        assert critical is True and await check() == (False, "unavailable")
        assert "user_event_bridge" not in runtime.shutdowns
    assert "user_service_state" in runtime.shutdowns


def _strict_composition(monkeypatch: pytest.MonkeyPatch) -> None:
    """What a strict composition needs before it reaches the bridge (WS-14.6)."""
    monkeypatch.setattr(service_auth, "_service_token_manager", None)
    monkeypatch.setenv("USER_SERVICE_FRONTEND_URL", "https://app.example.test")
    monkeypatch.setenv("AUTH_SECRET_KEY", "synthetic-signing-key-for-tests-0123456789")
    monkeypatch.setattr(main, "SPEC", dataclasses.replace(main.SPEC, environment="production"))


def _bridge_starts(monkeypatch: pytest.MonkeyPatch) -> None:
    import src.infrastructure.event_bridge as event_bridge

    class _Bridge:
        async def stop(self) -> None:
            return None

    async def _initialize(**_kwargs):
        return _Bridge()

    monkeypatch.setattr(event_bridge, "initialize_event_bridge", _initialize)


class _FakePlane:
    def __init__(self) -> None:
        self.subscriptions: list[tuple] = []

    def subscribe(self, topic, event_types, handler, *, group_id, max_attempts=5) -> None:
        self.subscriptions.append((topic, list(event_types), handler, group_id))

    def long_running_tasks(self) -> dict:
        return {}


@pytest.mark.asyncio
async def test_mvp_029_strict_without_an_event_plane_refuses_to_start(monkeypatch: pytest.MonkeyPatch) -> None:
    _strict_composition(monkeypatch)
    runtime = fake_runtime(redis=fakeredis.aioredis.FakeRedis(decode_responses=True), pg_pool=object(),
                           environment="production")
    _lifespan_on_fake_runtime(monkeypatch, runtime, ConnectionError("not used"))
    _bridge_starts(monkeypatch)
    with pytest.raises(StartupDependencyError) as refused:
        async with main.lifespan(FastAPI()):
            pytest.fail("a strict boot must not serve when no account can be erased everywhere")
    assert refused.value.component == "event_plane"


@pytest.mark.asyncio
@pytest.mark.parametrize("environment", ["development", "production"])
async def test_mvp_029_the_completion_tracker_subscribes_with_its_group(monkeypatch, environment) -> None:
    from src.domain.erasure import ERASURE_TRACKER_GROUP
    from src.infrastructure.postgres_repository import PostgresErasureRequestRepository

    if environment == "production":
        _strict_composition(monkeypatch)
    plane, app = _FakePlane(), FastAPI()
    runtime = fake_runtime(redis=fakeredis.aioredis.FakeRedis(decode_responses=True), event_plane=plane,
                           pg_pool=object(), environment=environment)
    _lifespan_on_fake_runtime(monkeypatch, runtime, ConnectionError("not used"))
    _bridge_starts(monkeypatch)
    async with main.lifespan(app):
        service = app.state.service.user_service
        assert plane.subscriptions == [
            ("solace.users", ["user.erasure.completed"], service.handle_erasure_completed, ERASURE_TRACKER_GROUP)]
        assert ERASURE_TRACKER_GROUP == "solace-group-erasure-user-service"
        assert service._event_plane is plane and service._strict is (environment == "production")
        assert isinstance(service._erasure_requests, PostgresErasureRequestRepository)
        assert "event_tables" in service._get_user_data_erasure().store_names


@pytest.mark.asyncio
async def test_mvp_029_a_real_event_plane_accepts_the_trackers_subscription(monkeypatch: pytest.MonkeyPatch) -> None:
    """The plane refuses an event type that does not exist."""
    from solace_events.service_plane import shutdown_service_event_plane, start_service_event_plane

    plane = await start_service_event_plane("user-service", pool=None, strict=False, use_mock=True)
    try:
        runtime = fake_runtime(redis=None, event_plane=plane, environment="development")
        _lifespan_on_fake_runtime(monkeypatch, runtime, ConnectionError("not used"))
        _bridge_starts(monkeypatch)
        async with main.lifespan(FastAPI()):
            assert plane.consumer_groups() == ("solace-group-erasure-user-service",)
    finally:
        await shutdown_service_event_plane("user-service")


@pytest.mark.asyncio
async def test_ws06_f3_live_sees_a_dead_erasure_tracker_and_the_stop_drains_it(monkeypatch: pytest.MonkeyPatch) -> None:
    """The tracker subscribes after the runtime registered the tasks of the plane, so the service registers it."""
    from solace_events.service_plane import shutdown_service_event_plane, start_service_event_plane
    from solace_infrastructure.runtime.bootstrap import ServiceRuntime, stop_service_runtime
    from src.domain.erasure import ERASURE_REPEAT_TASK

    name = "consumer:solace-group-erasure-user-service"
    plane = await start_service_event_plane("user-service", pool=None, strict=False, use_mock=True)
    try:
        runtime = ServiceRuntime(dataclasses.replace(main.SPEC, environment="development"))
        runtime.event_plane = plane
        _lifespan_on_fake_runtime(monkeypatch, runtime, ConnectionError("not used"))
        _bridge_starts(monkeypatch)
        async with main.lifespan(FastAPI()):
            assert runtime.dead_background_task() is None
            task = plane.long_running_tasks()[name]
            task.cancel()
            await asyncio.wait({task})
            assert runtime.dead_background_task() == name
            # Closers run in reverse: the repeats, which publish, end before the drain, and the handler in hand ends in
            # the drain, before its task is cancelled.
            steps = [step for step, _ in runtime._shutdown_closers]
            assert steps.index(name) < steps.index("event_plane_drain") < steps.index(ERASURE_REPEAT_TASK)
        await stop_service_runtime(runtime)
    finally:
        await shutdown_service_event_plane("user-service")


@pytest.mark.asyncio
async def test_mvp_029_dev_without_an_event_plane_boots_without_a_tracker(monkeypatch: pytest.MonkeyPatch) -> None:
    runtime, app = fake_runtime(redis=None, environment="development"), FastAPI()
    _lifespan_on_fake_runtime(monkeypatch, runtime, ConnectionError("not used"))
    _bridge_starts(monkeypatch)
    async with main.lifespan(app):
        assert "event_tables" not in app.state.service.user_service._get_user_data_erasure().store_names


@pytest.mark.asyncio
async def test_mvp_029_the_deletion_gets_the_oauth_account_store_that_identity_provides(monkeypatch) -> None:
    class _OAuthAccounts:
        async def delete_for_user(self, user_id, *, conn=None) -> int:
            return 0

    start_identity = main.start_identity

    async def _with_oauth_accounts(runtime, app) -> None:
        await start_identity(runtime, app)
        app.state.service.oauth_account_repository = _OAuthAccounts()  # WS-08.12

    monkeypatch.setattr(main, "start_identity", _with_oauth_accounts)
    state = await main.build_user_service_state(fake_runtime(redis=None), FastAPI())
    # Not one of the stores, which are erased while the account is still live (WS-14.F4).
    assert isinstance(state.user_service._oauth_accounts, _OAuthAccounts)


@pytest.mark.asyncio
@pytest.mark.parametrize("authorization", ["Basic abc", "Bearer", "Bearer a b"])
async def test_w142_sec_1_revoke_token_malformed_header_is_401(authorization: str) -> None:
    """W142-SEC-1: with no service-owned token-error handler, a malformed header is still a 401, not a 500."""
    import httpx
    from contextlib import asynccontextmanager

    @asynccontextmanager
    async def _no_lifespan(_app):
        yield

    app = create_service_app(main.SPEC, lifespan=_no_lifespan, routers=main.ROUTERS, title="probe")
    await main.build_user_service_state(fake_runtime(redis=None), app)
    transport = httpx.ASGITransport(app=app, raise_app_exceptions=False)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        resp = await client.post("/api/v1/auth/revoke-token", headers={"Authorization": authorization})
    assert resp.status_code == 401
    assert resp.headers.get("www-authenticate") == "Bearer"
