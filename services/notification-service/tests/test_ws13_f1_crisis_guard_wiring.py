"""WS-13.F1 (W0-close review CR-1), retargeted by WS-13.8: a strict start without a working crisis consumer, a durable
store or real alert settings is refused by the real lifespan, and a strict start with all of them consumes.

The unit tests of the parts call them directly, so a lost call in the lifespan (review mutation M1) or a guard that
refuses the allowed configuration (mutation M3) would pass every one of them. These drive ``main.lifespan`` itself.
Most replace the runtime bracket and the delivery-event bridge by recorders; the last ones keep the real bracket and
the real event plane. Strict = ``NOTIFICATION_SERVICE_ENV`` OR the bare ``ENVIRONMENT`` (D-14).
"""
from __future__ import annotations

import asyncio
import dataclasses
import functools
import json
from contextlib import asynccontextmanager
from types import SimpleNamespace

import pytest
from fastapi import FastAPI

import src.main as main
from solace_infrastructure.runtime import StartupDependencyError
from solace_infrastructure.runtime import bootstrap
from solace_security.keys import generate_rsa_keypair
from solace_security.phi_codec import PHIConfigError, reset_phi_codec
from src.domain.channels import ChannelRegistry
from src.infrastructure.crisis_alert_repository import InMemoryCrisisAlertRepository, PostgresCrisisAlertRepository
from src.infrastructure.delivery_repository import PostgresDeliveryRepository

STRICT = [("production", "production"), ("staging", "staging"), ("development", "production"), ("staging", "development")]
GROUP = "solace-group-notifications"
ERASURE_GROUP = "solace-group-erasure-notification-service"
SALT = "ENCRYPTION_SEARCH_HASH_SALT"
SETTINGS_ENV = {
    "NOTIFICATION_FALLBACK_ONCALL_EMAIL": "fallback-oncall@test.invalid", "NOTIFICATION_ACK_BASE_URL": "https://api.clinic.test",
    "SERVICE_USER_SERVICE_URL": "http://user-service:8001",
}


@functools.cache
def _token_env() -> dict[str, str]:
    """The RS256 keys that the real bracket asks for in strict (MVP-209)."""
    user_public = generate_rsa_keypair("u1")[1]
    private, public, name = generate_rsa_keypair("notification-service")
    return {
        "AUTH_ALGORITHM": "RS256", "AUTH_ACCEPT_LEGACY_HS256": "false", "AUTH_PUBLIC_KEYS_JSON": json.dumps({"u1": user_public}),
        "SERVICE_TOKEN_PRIVATE_KEY_PEM": private, "SERVICE_TOKEN_PUBLIC_KEYS_JSON": json.dumps({name: public}),
    }


@pytest.fixture(autouse=True)
def _forget_the_salt():
    """The salt and its strictness belong to the process: a strict start here must not reach the next test."""
    reset_phi_codec()
    yield
    reset_phi_codec()


class _Pool:
    """An asyncpg pool whose database is down."""

    def acquire(self):
        raise ConnectionError("no database in this test")


class _Plane:
    def __init__(self, *, enabled: bool = True) -> None:
        self.enabled, self.subscribed = enabled, []
        self._task = asyncio.create_task(asyncio.sleep(3600))

    def subscribe(self, topic, event_types, handler, *, group_id, max_attempts=5) -> None:
        self.subscribed.append((topic, group_id))

    def consumer_groups(self) -> tuple[str, ...]:
        return tuple(group for _, group in self.subscribed) if self.enabled else ()

    def long_running_tasks(self) -> dict:
        return {f"consumer:{group}": self._task for group in self.consumer_groups()}

    async def stop(self) -> None:
        self._task.cancel()


class _FakeRuntime:
    def __init__(self, *, pg_pool=None, event_plane=None) -> None:
        self.pg_pool, self.event_plane, self.service_tokens = pg_pool, event_plane, None
        self.tasks: dict = {}

    def register_background_task(self, name, task) -> None:
        self.tasks[name] = task

    def register_shutdown(self, name, closer) -> None: ...

    def register_readiness_check(self, name, check, *, critical=True) -> None: ...


def _environment(monkeypatch, service_env: str, bare_env: str) -> None:
    monkeypatch.setenv("ENVIRONMENT", bare_env)
    monkeypatch.setattr(main.SETTINGS.service, "env", service_env)
    monkeypatch.setattr(main, "SPEC", dataclasses.replace(main.SPEC, environment=service_env))
    for name, value in (SETTINGS_ENV | _token_env()).items():
        monkeypatch.setenv(name, value)
    monkeypatch.setenv(SALT, "unit-test-search-salt-0123456789abcdef")


async def _boot(monkeypatch, runtime: _FakeRuntime) -> SimpleNamespace:
    """Run the lifespan on ``runtime`` and return what it left on ``app.state``."""
    app = FastAPI()

    @asynccontextmanager
    async def _runtime(app, spec):
        yield runtime

    def _create(settings, *, environment: str, deliveries=None):
        assert (settings, environment) == (main.SETTINGS, main.SETTINGS.service.env)
        return SimpleNamespace(channel_registry=ChannelRegistry())

    async def _bridge(runtime, initialize):
        return None

    monkeypatch.setattr(main, "service_runtime", _runtime)
    monkeypatch.setattr(main, "_create_notification_service", _create)
    monkeypatch.setattr(main, "_start_event_bridge", _bridge)
    try:
        async with main.lifespan(app):
            await asyncio.sleep(0)
            assert not any(task.done() for task in runtime.tasks.values())
            return SimpleNamespace(**app.state._state)
    finally:
        tasks = list(runtime.tasks.values())
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)


@pytest.mark.parametrize(("service_env", "bare_env"), STRICT)
@pytest.mark.parametrize("plane", ["none", "disabled"])
async def test_strict_lifespan_without_a_crisis_consumer_is_refused(monkeypatch, service_env, bare_env, plane):
    _environment(monkeypatch, service_env, bare_env)
    runtime = _FakeRuntime(pg_pool=_Pool(), event_plane=None if plane == "none" else _Plane(enabled=False))
    with pytest.raises(StartupDependencyError) as exc:
        await _boot(monkeypatch, runtime)
    assert exc.value.component == "safety_consumer" and runtime.tasks == {}


@pytest.mark.parametrize(("service_env", "bare_env"), STRICT)
async def test_strict_lifespan_without_a_postgres_pool_is_refused(monkeypatch, service_env, bare_env):
    """Episodes and pending pages in memory are lost on a restart: a patient whose page failed is forgotten."""
    _environment(monkeypatch, service_env, bare_env)
    plane = _Plane()
    with pytest.raises(StartupDependencyError) as exc:
        await _boot(monkeypatch, _FakeRuntime(pg_pool=None, event_plane=plane))
    assert exc.value.component == "notification_store" and plane.subscribed == []


@pytest.mark.parametrize(("service_env", "bare_env"), STRICT)
@pytest.mark.parametrize("name", list(SETTINGS_ENV))
async def test_strict_lifespan_with_a_placeholder_alert_setting_is_refused(monkeypatch, service_env, bare_env, name):
    _environment(monkeypatch, service_env, bare_env)
    monkeypatch.setenv(name, "")
    plane = _Plane()
    with pytest.raises(StartupDependencyError) as exc:
        await _boot(monkeypatch, _FakeRuntime(pg_pool=_Pool(), event_plane=plane))
    assert exc.value.component == "notification_settings" and name in str(exc.value) and plane.subscribed == []


@pytest.mark.parametrize(("service_env", "bare_env"), STRICT)
async def test_strict_lifespan_with_everything_in_place_consumes_and_sweeps(monkeypatch, service_env, bare_env):
    _environment(monkeypatch, service_env, bare_env)
    plane, pool = _Plane(), _Pool()
    runtime = _FakeRuntime(pg_pool=pool, event_plane=plane)
    state = await _boot(monkeypatch, runtime)
    # The crisis consumer first: nothing about an erasure may keep it from starting.
    assert plane.subscribed == [("solace.safety", GROUP), ("solace.users", ERASURE_GROUP)]
    assert set(runtime.tasks) == {f"consumer:{GROUP}", f"consumer:{ERASURE_GROUP}", "risk_digest", "crisis_page_retry", "crisis_repager"}
    assert set(state.background_tasks) == {"risk_digest", "crisis_page_retry", "crisis_repager"}
    assert isinstance(state.crisis_alerts, PostgresCrisisAlertRepository) and state.crisis_alerts._pool is pool
    assert isinstance(state.deliveries, PostgresDeliveryRepository) and state.deliveries._pool is pool


@pytest.mark.parametrize(("service_env", "bare_env"), STRICT)
@pytest.mark.parametrize("salt", [None, "too-short"])
async def test_mvp_029_strict_lifespan_without_the_search_salt_is_refused(monkeypatch, service_env, bare_env, salt):
    """An unsalted pseudonym can be traced back to the user. Refused before the first event, so no page is half handled."""
    _environment(monkeypatch, service_env, bare_env)
    if salt is None:
        monkeypatch.delenv(SALT)
    else:
        monkeypatch.setenv(SALT, salt)
    plane = _Plane()
    runtime = _FakeRuntime(pg_pool=_Pool(), event_plane=plane)
    with pytest.raises(PHIConfigError, match=SALT):
        await _boot(monkeypatch, runtime)
    assert plane.subscribed == [] and runtime.tasks == {}


@pytest.mark.parametrize("env", ["development", "test"])
async def test_non_strict_lifespan_without_plane_and_pool_still_boots(monkeypatch, env):
    _environment(monkeypatch, env, env)
    for name in (*SETTINGS_ENV, SALT):
        monkeypatch.delenv(name)
    runtime = _FakeRuntime()
    state = await _boot(monkeypatch, runtime)
    assert isinstance(state.crisis_alerts, InMemoryCrisisAlertRepository)
    assert set(runtime.tasks) == {"risk_digest", "crisis_page_retry", "crisis_repager"}


# --- the real runtime bracket and the real event plane --------------------------------------------------------------


def _real_bracket(monkeypatch, *, pool) -> None:
    """The start-up guards and the datastores are stood in for; everything after them is real."""
    async def _started(value):
        return value

    monkeypatch.setattr(bootstrap.ProductionGuards, "assert_startup", lambda *a, **kw: None)
    monkeypatch.setattr(bootstrap, "start_postgres", lambda spec, runtime: _started(pool))
    monkeypatch.setattr(bootstrap, "start_redis", lambda spec, runtime: _started(None))
    monkeypatch.setenv("AUTH_SECRET_KEY", "unit-test-key-that-is-long-enough-0123456789")
    monkeypatch.setenv("AUDIT_HMAC_KEY", "synthetic-audit-key-that-is-long-enough-0123456789")
    monkeypatch.setenv("AUDIT_HMAC_RETIRED_KEYS_JSON", "")
    monkeypatch.setattr("solace_security.audit_runtime._runtime", None)  # the start configures it; put back afterwards
    monkeypatch.setenv("KAFKA_BOOTSTRAP_SERVERS", "kafka:29092")


@pytest.mark.parametrize(("service_env", "bare_env"), STRICT)
@pytest.mark.parametrize("fault", ["events_off", "no_pool", "local_broker"])
async def test_a_strict_start_that_could_lose_a_crisis_event_is_refused(monkeypatch, service_env, bare_env, fault):
    _environment(monkeypatch, service_env, bare_env)
    _real_bracket(monkeypatch, pool=None if fault == "no_pool" else _Pool())
    if fault == "no_pool":  # the audit trail starts first and refuses this too; here the event plane must do it
        monkeypatch.setattr(main, "SPEC", dataclasses.replace(main.SPEC, audited=False))
    if fault == "events_off":
        monkeypatch.setenv("EVENTS_ENABLED", "false")
    if fault == "local_broker":
        monkeypatch.setenv("KAFKA_BOOTSTRAP_SERVERS", "localhost:29092")
    with pytest.raises(StartupDependencyError) as exc:
        async with main.lifespan(FastAPI()):
            pytest.fail("the service started")
    assert exc.value.component == "event_plane"


async def test_the_old_mock_switch_never_replaces_the_broker(monkeypatch):
    """KAFKA_USE_MOCK used to put the crisis consumer on an in-process queue; strict refused it. Nothing reads it now."""
    from solace_events.service_plane import ServiceEventPlane
    monkeypatch.setenv("KAFKA_USE_MOCK", "true")
    monkeypatch.setenv("KAFKA_ENABLED", "false")
    plane = ServiceEventPlane("notification-service-test", pool=None, strict=False)
    runtime = _FakeRuntime(event_plane=plane)
    main._start_crisis_consumer(runtime, pager=object(), digest=object())
    assert type(plane._groups[GROUP].consumer._consumer).__name__ == "AIOKafkaConsumerAdapter"
