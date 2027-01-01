"""MVP-332 (event plane): the plane is started by the runtime, gated by SPEC, and stopped before the pool closes.

Also the service token manager (IF-04), which the runtime initialises for every service, and the shared rate limiter,
which ``create_service_app`` installs when the spec asks for it.
"""
import asyncio
import functools
import os

import pytest
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from structlog.testing import capture_logs

from solace_events.errors import EventPlaneConfigError, EventPlaneNotStartedError
from solace_events.service_plane import get_service_event_plane
from solace_infrastructure.runtime import (ServiceRuntimeSpec, StartupDependencyError,
                                          create_service_app, start_service_runtime, stop_service_runtime)
from solace_infrastructure.runtime import bootstrap as bs
from solace_infrastructure.runtime.http import RequestBodyLimitMiddleware, RequestContextMiddleware
from solace_security import service_auth
from solace_security.rate_limit import RateLimitMiddleware
# `calls` and `fakes` come from tests/bootstrap/conftest.py (WS-04.4)


class Plane:
    """A plane with one task that runs until ``stop()`` and one that ends by itself, like the real one's connector."""

    def __init__(self, calls, ready=(True, "connected")):
        self.calls = calls
        self.ready = ready
        self.stopping = asyncio.Event()
        self.poller = asyncio.create_task(self._poll())
        self.connector = asyncio.create_task(asyncio.sleep(0))

    async def _poll(self):
        try:
            await self.stopping.wait()
            self.calls.append("poller.finished")
        except asyncio.CancelledError:
            self.calls.append("poller.cancelled")
            raise

    def readiness(self):
        return self.ready

    def long_running_tasks(self):
        return {"outbox_poller": self.poller}

    def background_tasks(self):
        return {"outbox_poller": self.poller, "producer_connector": self.connector}

    async def stop(self):
        self.calls.append("plane.stop")
        self.stopping.set()
        await self.poller


def _spec(env="staging", **kw):
    base = dict(uses_postgres=True, uses_redis=True, event_plane="publish_consume")
    base.update(kw)
    return ServiceRuntimeSpec(service_name="notification-service", environment=env, **base)


@pytest.fixture
def plane_start(calls, monkeypatch):
    """Replace the plane's start; returns what the runtime passed to it and the planes it got."""
    seen = {"planes": []}

    async def fake_start(service_name, *, pool, kafka_settings=None, strict):
        seen.update(service_name=service_name, pool=pool, strict=strict)
        seen["planes"].append(Plane(calls))
        return seen["planes"][-1]

    monkeypatch.setattr(bs, "start_service_event_plane", fake_start)
    return seen


def _plane_start_fails(monkeypatch, error):
    async def boom(*a, **k):
        raise error

    monkeypatch.setattr(bs, "start_service_event_plane", boom)


# --------------------------------------------------------------------------- the event plane


async def test_event_plane_started_with_pool_and_strictness(fakes, calls, plane_start):
    rt = await start_service_runtime(FastAPI(), _spec())
    [plane] = plane_start.pop("planes")
    assert plane_start == {"service_name": "notification-service", "pool": fakes, "strict": True}
    assert rt.event_plane is plane
    report = await rt.evaluate_readiness()
    assert report.checks["event_plane"].critical and report.checks["event_plane"].ok
    await stop_service_runtime(rt)
    assert calls.index("plane.stop") < calls.index("pg.close_all")


async def test_no_event_plane_when_spec_says_none(fakes, monkeypatch):
    monkeypatch.setattr(bs, "start_service_event_plane", pytest.fail)
    rt = await start_service_runtime(FastAPI(), _spec(event_plane="none"))
    assert rt.event_plane is None
    assert "event_plane" not in (await rt.evaluate_readiness()).checks
    await stop_service_runtime(rt)


@pytest.mark.parametrize("own, bare, strict", [
    ("development", "production", True), ("staging", "development", True), ("development", "development", False),
])
async def test_the_plane_is_strict_when_either_environment_is(fakes, monkeypatch, plane_start, own, bare, strict):
    monkeypatch.setenv("ENVIRONMENT", bare)
    rt = await start_service_runtime(FastAPI(), _spec(own))
    assert plane_start["strict"] is strict
    await stop_service_runtime(rt)


async def test_strict_event_plane_failure_is_fatal(fakes, calls, monkeypatch):
    _plane_start_fails(monkeypatch, ConnectionError("kafka down"))
    with pytest.raises(StartupDependencyError) as exc:
        await start_service_runtime(FastAPI(), _spec("production"))
    assert exc.value.component == "event_plane"
    assert [c for c in calls if c in ("redis.aclose", "pg.close_all")] == ["redis.aclose", "pg.close_all"]


async def test_dev_event_plane_failure_degrades_ready(fakes, monkeypatch):
    _plane_start_fails(monkeypatch, ConnectionError("kafka down"))
    rt = await start_service_runtime(FastAPI(), _spec("development"))
    report = await rt.evaluate_readiness()
    assert report.checks["event_plane"].ok is False and report.checks["event_plane"].critical is True
    assert report.ready is False and rt.event_plane is None
    await stop_service_runtime(rt)


@pytest.mark.parametrize("env", ["production", "development"])
async def test_a_failed_plane_start_never_shows_the_error_text(fakes, monkeypatch, env):
    _plane_start_fails(monkeypatch, ConnectionError("broker svc:s3cret@kafka:9092 refused"))
    shown = ""
    with capture_logs() as logs:
        try:
            rt = await start_service_runtime(FastAPI(), _spec(env))
        except StartupDependencyError as exc:
            shown = str(exc)
            assert exc.__cause__ is None and exc.__context__ is None
        else:
            shown = (await rt.evaluate_readiness()).checks["event_plane"].detail
            await stop_service_runtime(rt)
    assert "ConnectionError" in shown and "s3cret" not in shown + repr(logs)


async def test_a_refused_plane_configuration_names_the_variable(fakes, monkeypatch):
    _plane_start_fails(monkeypatch, EventPlaneConfigError("KAFKA_BOOTSTRAP_SERVERS is not set"))
    with capture_logs() as logs, pytest.raises(StartupDependencyError) as exc:
        await start_service_runtime(FastAPI(), _spec("staging"))
    assert exc.value.component == "event_plane"
    assert any("KAFKA_BOOTSTRAP_SERVERS is not set" in str(e.get("reason")) for e in logs)


async def test_readiness_follows_the_plane(fakes, calls, plane_start, monkeypatch):
    monkeypatch.setattr(bs, "READINESS_CACHE_SECONDS", 0.0)
    rt = await start_service_runtime(FastAPI(), _spec())
    assert (await rt.evaluate_readiness()).ready is True
    plane_start["planes"][0].ready = (False, "kafka producer not connected")
    report = await rt.evaluate_readiness()
    assert report.ready is False
    assert report.checks["event_plane"].detail == "kafka producer not connected"
    await stop_service_runtime(rt)


async def test_live_watches_the_long_running_plane_tasks_only(fakes, plane_start):
    rt = await start_service_runtime(FastAPI(), _spec())
    [plane] = plane_start["planes"]
    await plane.connector  # it ends normally, which must not turn /live red
    assert rt.dead_background_task() is None
    plane.poller.cancel()
    await asyncio.wait({plane.poller})
    assert rt.dead_background_task() == "outbox_poller"
    plane.stop = functools.partial(asyncio.sleep, 0)  # its poller is dead already
    await stop_service_runtime(rt)


async def test_the_plane_stops_itself_before_its_tasks_are_cancelled(fakes, calls, plane_start):
    rt = await start_service_runtime(FastAPI(), _spec())

    async def service_stop():
        calls.append("service.stop")

    rt.register_shutdown("service", service_stop)
    await stop_service_runtime(rt)
    order = [c for c in calls if c in ("service.stop", "plane.stop", "poller.finished", "poller.cancelled",
                                       "redis.aclose", "pg.close_all")]
    assert order == ["service.stop", "plane.stop", "poller.finished", "redis.aclose", "pg.close_all"]


async def test_two_lifespans_in_one_process_each_get_a_running_real_plane(fakes, monkeypatch):
    real = functools.partial(bs.start_service_event_plane, use_mock=True)
    monkeypatch.setattr(bs, "start_service_event_plane", real)
    planes = []
    for _ in range(2):
        rt = await start_service_runtime(FastAPI(), _spec("development", uses_postgres=False))
        planes.append(rt.event_plane)
        assert get_service_event_plane("notification-service") is rt.event_plane
        assert set(rt.event_plane.long_running_tasks()) == {"outbox_poller", "dlq_reaper", "metrics_sampler", "retention_purger"}
        assert rt.dead_background_task() is None
        assert (await rt.evaluate_readiness()).checks["event_plane"].detail.startswith("in-memory outbox")
        await stop_service_runtime(rt)
        with pytest.raises(EventPlaneNotStartedError):
            get_service_event_plane("notification-service")
    assert planes[0] is not planes[1]


IGNORED = "event_plane_ignores_setting"
DEFAULT_BROKER = "event_plane_default_broker"


async def _kafka_warnings(spec):
    """``(event, variable)`` of every warning about the broker settings while the runtime starts."""
    with capture_logs() as logs:
        rt = await start_service_runtime(FastAPI(), spec)
    await stop_service_runtime(rt)
    assert "other-broker" not in repr(logs)  # a warning names the variable, never its value
    return [(e["event"], e["variable"]) for e in logs if e["event"] in (IGNORED, DEFAULT_BROKER)]


@pytest.fixture
def kafka_env(monkeypatch, tmp_path):
    """Only the broker settings that a test sets: no ``.env`` file and no variable from outside."""
    monkeypatch.chdir(tmp_path)
    for name in [name for name in os.environ if "KAFKA_" in name.upper()]:
        monkeypatch.delenv(name)
    monkeypatch.delenv("EVENTS_ENABLED", raising=False)
    monkeypatch.setenv("KAFKA_BOOTSTRAP_SERVERS", "kafka:9092")
    return tmp_path


@pytest.mark.parametrize("service, variable, value", [
    ("safety-service", "SAFETY_KAFKA_USE_MOCK", "true"),
    ("therapy-service", "THERAPY_KAFKA_USE_MOCK", "1"),
    ("notification-service", "KAFKA_USE_MOCK", "Yes"),
    ("safety-service", "SAFETY_KAFKA_BOOTSTRAP_SERVERS", "other-broker:9092"),
    ("user-service", "USER_KAFKA_BOOTSTRAP_SERVERS", "other-broker:9092"),
])
@pytest.mark.parametrize("source", ["environment", "dotenv"])
async def test_a_broker_setting_that_the_plane_ignores_is_warned_about(
        fakes, plane_start, kafka_env, monkeypatch, service, variable, value, source):
    if source == "environment":
        monkeypatch.setenv(variable, value)
    else:
        (kafka_env / ".env").write_text(f"{variable}={value}\n")
    spec = ServiceRuntimeSpec(service_name=service, environment="development", event_plane="publish")
    assert await _kafka_warnings(spec) == [(IGNORED, variable)]


async def test_broker_settings_that_agree_with_the_plane_are_not_warned_about(
        fakes, plane_start, kafka_env, monkeypatch):
    monkeypatch.setenv("SAFETY_KAFKA_BOOTSTRAP_SERVERS", "kafka:9092")  # the broker of the plane
    monkeypatch.setenv("SAFETY_KAFKA_USE_MOCK", "false")
    monkeypatch.setenv("THERAPY_KAFKA_USE_MOCK", "true")  # another service's
    spec = ServiceRuntimeSpec(service_name="safety-service", environment="development", event_plane="publish")
    assert await _kafka_warnings(spec) == []


async def test_an_unset_broker_address_is_warned_about(fakes, plane_start, kafka_env, monkeypatch):
    monkeypatch.delenv("KAFKA_BOOTSTRAP_SERVERS")
    spec = ServiceRuntimeSpec(service_name="safety-service", environment="development", event_plane="publish")
    assert await _kafka_warnings(spec) == [(DEFAULT_BROKER, "KAFKA_BOOTSTRAP_SERVERS")]


async def test_a_service_without_a_plane_gets_no_broker_warning(fakes, kafka_env, monkeypatch):
    monkeypatch.delenv("KAFKA_BOOTSTRAP_SERVERS")
    monkeypatch.setenv("KAFKA_USE_MOCK", "true")
    assert await _kafka_warnings(_spec("development", event_plane="none")) == []


@pytest.mark.parametrize("off", ["false", "0", "off", ""])
async def test_a_disabled_plane_uses_no_broker_and_gets_no_broker_warning(fakes, kafka_env, monkeypatch, off):
    monkeypatch.setenv("EVENTS_ENABLED", off)
    monkeypatch.delenv("KAFKA_BOOTSTRAP_SERVERS")
    monkeypatch.setenv("KAFKA_USE_MOCK", "true")
    monkeypatch.setenv("NOTIFICATION_KAFKA_BOOTSTRAP_SERVERS", "other-broker:9092")
    assert await _kafka_warnings(_spec("development")) == []


async def test_an_invalid_broker_setting_does_not_stop_a_disabled_plane(fakes, kafka_env, monkeypatch):
    monkeypatch.setenv("EVENTS_ENABLED", "false")
    monkeypatch.setenv("KAFKA_SECURITY_PROTOCOL", "bogus")
    rt = await start_service_runtime(FastAPI(), _spec("development", uses_postgres=False))
    assert rt.event_plane is not None
    assert (await rt.evaluate_readiness()).checks["event_plane"].detail == "events disabled"
    await stop_service_runtime(rt)


async def test_a_failing_settings_check_does_not_decide_whether_the_plane_starts(
        fakes, plane_start, kafka_env, monkeypatch):
    monkeypatch.setenv("KAFKA_SECURITY_PROTOCOL", "bogus")
    with capture_logs() as logs:
        rt = await start_service_runtime(FastAPI(), _spec("staging"))
    assert rt.event_plane is plane_start["planes"][0]
    [failed] = [e for e in logs if e["event"] == "event_plane_settings_check_failed"]
    assert failed["error_type"] == "ValidationError" and "bogus" not in repr(logs)
    await stop_service_runtime(rt)


async def test_strict_names_the_missing_broker_whatever_the_settings_check_meets(fakes, kafka_env, monkeypatch):
    monkeypatch.delenv("KAFKA_BOOTSTRAP_SERVERS")
    monkeypatch.setenv("KAFKA_SECURITY_PROTOCOL", "bogus")
    with capture_logs() as logs, pytest.raises(StartupDependencyError):
        await start_service_runtime(FastAPI(), _spec("staging"))
    [refused] = [e for e in logs if e["event"] == "event_plane_config_refused"]
    assert "KAFKA_BOOTSTRAP_SERVERS is not set" in refused["reason"] and "bogus" not in repr(logs)


async def test_an_invalid_broker_setting_still_fails_an_enabled_plane(fakes, kafka_env, monkeypatch):
    monkeypatch.setenv("KAFKA_SECURITY_PROTOCOL", "bogus")
    rt = await start_service_runtime(FastAPI(), _spec("development", uses_postgres=False))
    assert rt.event_plane is None
    check = (await rt.evaluate_readiness()).checks["event_plane"]
    assert (check.ok, check.detail) == (False, "ValidationError")
    await stop_service_runtime(rt)


# --------------------------------------------------------------------------- service tokens


async def test_service_tokens_are_minted_at_startup(fakes, monkeypatch):
    monkeypatch.setenv("AUTH_SECRET_KEY", "x" * 48)
    monkeypatch.setattr(bs, "start_service_event_plane", lambda *a, **k: None)
    rt = await start_service_runtime(FastAPI(), _spec("development", event_plane="none"))
    assert rt.service_tokens is not None
    assert rt.service_tokens.create_service_token("notification-service").token
    check = (await rt.evaluate_readiness()).checks["service_tokens"]
    assert check.ok and check.critical
    await stop_service_runtime(rt)


async def test_service_auth_headers_work_after_startup(fakes):
    rt = await start_service_runtime(FastAPI(), _spec(event_plane="none"))
    assert service_auth.get_service_token_manager() is rt.service_tokens
    headers = await service_auth.service_auth_headers("user-service")
    checked = rt.service_tokens.validate_service_token(headers["Authorization"].removeprefix("Bearer "), [])
    assert (checked.authenticated, checked.service_name) == (True, "notification-service")
    await stop_service_runtime(rt)


@pytest.mark.parametrize("key", [None, "too-short"])
async def test_strict_refuses_to_start_without_a_usable_signing_key(fakes, calls, monkeypatch, key):
    monkeypatch.delenv("AUTH_SECRET_KEY")
    if key is not None:
        monkeypatch.setenv("AUTH_SECRET_KEY", key)
    with capture_logs() as logs, pytest.raises(StartupDependencyError, match="AUTH_SECRET_KEY") as exc:
        await start_service_runtime(FastAPI(), _spec("production", event_plane="none"))
    assert exc.value.component == "service_tokens" and exc.value.__suppress_context__ is True
    assert "too-short" not in str(exc.value) + repr(logs)
    assert "pg.close_all" in calls


@pytest.mark.parametrize("key", [None, "too-short"])
async def test_dev_without_a_usable_signing_key_boots_not_ready(fakes, monkeypatch, key):
    monkeypatch.delenv("AUTH_SECRET_KEY")
    if key is not None:
        monkeypatch.setenv("AUTH_SECRET_KEY", key)
    with capture_logs() as logs:
        rt = await start_service_runtime(FastAPI(), _spec("development", event_plane="none"))
    report = await rt.evaluate_readiness()
    assert report.checks["service_tokens"].ok is False and report.ready is False
    assert rt.service_tokens is None
    assert [e["log_level"] for e in logs if e["event"] == "service_auth_unavailable"] == ["warning"]
    assert "too-short" not in repr(logs)
    await stop_service_runtime(rt)


async def test_a_token_that_can_no_longer_be_minted_makes_the_service_unready(fakes, monkeypatch):
    rt = await start_service_runtime(FastAPI(), _spec(event_plane="none"))
    rt.service_tokens.clear_cache()  # the start-up token has expired

    def refuse(*a, **k):
        raise ValueError("no key")

    monkeypatch.setattr(rt.service_tokens, "create_service_token", refuse)
    assert (await rt.evaluate_readiness()).checks["service_tokens"].ok is False
    await stop_service_runtime(rt)


# --------------------------------------------------------------------------- rate limiting


def test_rate_limiting_installed_only_when_flagged(monkeypatch):
    seen = []
    monkeypatch.setattr(bs, "install_rate_limiting", lambda app, spec: seen.append(spec.service_name))
    for flag in (True, False):
        spec = ServiceRuntimeSpec(service_name="user-service", environment="development", rate_limited=flag)
        create_service_app(spec, lifespan=None, routers=[], title="t")
    assert seen == ["user-service"]


def test_the_limiter_sits_inside_cors_and_the_request_context(monkeypatch):
    monkeypatch.setenv("ENVIRONMENT", "development")
    monkeypatch.setenv("CORS_ALLOWED_ORIGINS", "https://app.example.test")
    monkeypatch.setenv("REDIS_URL", "redis://:p4ss@redis:6379/0")
    spec = ServiceRuntimeSpec(service_name="user-service", environment="development", rate_limited=True, edge=True)
    app = create_service_app(spec, lifespan=None, routers=[], title="t")
    assert [entry.cls for entry in app.user_middleware] == [
        CORSMiddleware, RequestContextMiddleware, RateLimitMiddleware, RequestBodyLimitMiddleware]


@pytest.mark.parametrize("own, bare", [("production", "development"), ("development", "staging")])
def test_strict_rate_limiting_without_redis_refuses_to_start(monkeypatch, own, bare):
    monkeypatch.setenv("ENVIRONMENT", bare)
    monkeypatch.delenv("REDIS_URL", raising=False)
    spec = ServiceRuntimeSpec(service_name="user-service", environment=own, rate_limited=True)
    with pytest.raises(StartupDependencyError) as exc:
        create_service_app(spec, lifespan=None, routers=[], title="t")
    assert exc.value.component == "rate_limiting" and "REDIS_URL" in exc.value.reason
