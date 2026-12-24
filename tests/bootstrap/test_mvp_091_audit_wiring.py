"""Supports MVP-091 and MVP-364: audited services configure the audit trail at startup; strict failures are fatal."""
import json
import re
import secrets
import traceback
import uuid
from contextlib import asynccontextmanager
from pathlib import Path

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from deploy.env.registry import load_registry
from solace_infrastructure.runtime import (
    ServiceRuntimeSpec,
    StartupDependencyError,
    create_service_app,
    service_runtime,
    start_service_runtime,
    stop_service_runtime,
)
from solace_infrastructure.runtime import bootstrap as bs
from solace_infrastructure.runtime import datastores as ds
from solace_infrastructure.runtime.logging import (
    configure_service_logging as real_configure_logging,
)
from solace_security import audit_runtime as ar
from solace_security.audit import AuditEventType, AuditOutcome
from solace_security.production_guards import ProductionGuards, ProductionSecurityError
from solace_testing.realinfra import (  # noqa: F401 - a fixture is found by name
    load_compose_yaml,
    pg_migrated,
)

# `calls` and `fakes` come from tests/bootstrap/conftest.py (WS-04.4)

REPO = Path(__file__).resolve().parents[2]
KEY, RETIRED = "AUDIT_HMAC_KEY", "AUDIT_HMAC_RETIRED_KEYS_JSON"
REAL_GUARDS = ProductionGuards.__dict__["assert_startup"]
REAL_SCHEMA_HEAD_CHECK = ds._schema_head_check


def _spec(env, audited=True, **kw):
    base = {"service_name": "user-service", "uses_postgres": True, "uses_redis": True}
    return ServiceRuntimeSpec(environment=env, audited=audited, **(base | kw))


def _stub(monkeypatch, result=None, seen=None):
    async def cfg(name, pool, **kw):
        if seen is not None:
            seen.append((name, pool, kw))
        if result is not None:
            raise result
    monkeypatch.setattr(bs, "configure_service_audit", cfg)


async def test_audit_configured_with_the_service_pool(fakes, monkeypatch):
    seen = []
    _stub(monkeypatch, seen=seen)
    rt = await start_service_runtime(FastAPI(), _spec("production"))
    [(name, pool, _)] = seen
    assert name == "user-service" and pool is fakes
    check = (await rt.evaluate_readiness()).checks["audit"]
    assert check.ok and check.critical
    await stop_service_runtime(rt)


async def test_strict_audit_failure_is_fatal(fakes, monkeypatch):
    _stub(monkeypatch, RuntimeError("audit_events missing"))
    with pytest.raises(StartupDependencyError) as exc:
        await start_service_runtime(FastAPI(), _spec("staging"))
    assert exc.value.component == "audit"


async def test_dev_audit_failure_degrades_ready(fakes, monkeypatch):
    _stub(monkeypatch, ar.AuditConfigError("missing"))
    rt = await start_service_runtime(FastAPI(), _spec("development"))
    report = await rt.evaluate_readiness()
    check = report.checks["audit"]
    assert (check.ok, check.critical, check.detail, report.ready) == (False, True, "AuditConfigError", False)
    await stop_service_runtime(rt)


async def test_unaudited_service_skips_audit(fakes, monkeypatch):
    monkeypatch.setattr(bs, "configure_service_audit", lambda *a, **kw: pytest.fail("the audit trail was configured"))
    rt = await start_service_runtime(FastAPI(), _spec("production", audited=False))
    assert "audit" not in (await rt.evaluate_readiness()).checks
    await stop_service_runtime(rt)


@pytest.mark.parametrize("own, bare, strict", [
    ("staging", "development", True), ("development", "production", True), ("development", "development", False),
])
async def test_audit_gets_the_services_own_strictness(fakes, monkeypatch, own, bare, strict):
    seen = []
    monkeypatch.setenv("ENVIRONMENT", bare)
    _stub(monkeypatch, seen=seen)
    rt = await start_service_runtime(FastAPI(), _spec(own))
    assert [kw for _, _, kw in seen] == [{"strict": strict}]
    await stop_service_runtime(rt)


async def test_audit_is_configured_after_the_codec_and_before_anything_that_consumes(fakes, calls, monkeypatch):
    real_tokens = bs.start_service_tokens
    monkeypatch.setattr(bs, "get_phi_codec", lambda **kw: calls.append("codec") or object())
    monkeypatch.setattr(bs, "start_service_tokens", lambda *a: calls.append("tokens") or real_tokens(*a))

    async def cfg(name, pool, **kw):
        calls.append("audit")

    async def no_plane(spec, runtime):
        calls.append("plane")

    monkeypatch.setattr(bs, "configure_service_audit", cfg)
    monkeypatch.setattr(bs, "_start_event_plane", no_plane)
    rt = await start_service_runtime(
        FastAPI(), _spec("production", handles_phi=True, event_plane="publish_consume"))
    steps = [c for c in calls if c in ("get_pool:default", "redis.ping", "codec", "audit", "tokens", "plane")]
    assert steps == ["get_pool:default", "redis.ping", "codec", "audit", "tokens", "plane"]
    await stop_service_runtime(rt)


async def test_a_refused_audit_starts_no_consumer_and_closes_the_datastores(fakes, calls, monkeypatch):
    monkeypatch.setenv(KEY, "too-short")
    monkeypatch.setattr(bs, "start_service_tokens", lambda *a: pytest.fail("tokens were started"))
    monkeypatch.setattr(bs, "start_service_event_plane", lambda *a, **k: pytest.fail("the plane was started"))
    app = FastAPI()
    with pytest.raises(StartupDependencyError) as exc:
        await start_service_runtime(app, _spec("production", event_plane="publish_consume"))
    assert exc.value.component == "audit"
    assert calls[-2:] == ["redis.aclose", "pg.close_all"] and not hasattr(app.state, "runtime")


# ------------------------------------------------------------- no pool: a failed component, never a silent skip


async def test_dev_without_postgres_reports_the_audit_as_failed(fakes, monkeypatch):
    async def down(name="default"):
        raise OSError("refused")
    monkeypatch.setattr(ds.ConnectionPoolManager, "get_pool", down)
    monkeypatch.setattr(bs, "configure_service_audit", lambda *a, **kw: pytest.fail("configured without a pool"))
    rt = await start_service_runtime(FastAPI(), _spec("development"))
    checks = (await rt.evaluate_readiness()).checks
    assert checks["postgres"].ok is False and checks["audit"].ok is False and checks["audit"].critical
    await stop_service_runtime(rt)


async def test_an_audited_spec_without_postgres_does_not_start_in_strict(fakes):
    with pytest.raises(StartupDependencyError) as exc:
        await start_service_runtime(FastAPI(), _spec("production", uses_postgres=False))
    assert exc.value.component == "audit"


# ------------------------------------------------------------- the key is a required strict secret (C-4, SEC-4)


def test_audited_services_require_the_hmac_key():
    assert bs.required_secrets_for(_spec("production")) == (
        "AUTH_SECRET_KEY", "POSTGRES_PASSWORD", "REDIS_URL", KEY)
    assert KEY not in bs.required_secrets_for(_spec("production", audited=False))


@pytest.mark.parametrize("value", [None, "", "   "])
@pytest.mark.parametrize("env", ["staging", "production"])
async def test_strict_does_not_start_without_the_key(fakes, calls, monkeypatch, strict_secrets, env, value):
    """The real guards, before any connection is opened."""
    monkeypatch.setattr(ProductionGuards, "assert_startup", REAL_GUARDS)
    monkeypatch.setenv("ENVIRONMENT", env)
    monkeypatch.setenv("REDIS_URL", f"redis://:{secrets.token_urlsafe(24)}@redis:6379/0")
    for name in ("REDIS_URL", KEY):   # strict_secrets names the files of the others (WS-04.11)
        monkeypatch.setenv(f"{name}_FILE", f"/run/secrets/{name}")
    monkeypatch.delenv(KEY) if value is None else monkeypatch.setenv(KEY, value)
    with pytest.raises(ProductionSecurityError) as exc:
        await start_service_runtime(FastAPI(), _spec(env))
    assert [violation.split(" ")[0] for violation in exc.value.violations] == [KEY]
    assert calls == []


# ------------------------------------------------------------- the real configuration, from AUDIT_*


async def _written_by(monkeypatch):
    """Which service and strictness ``audit()`` writes with now, or None when it is not configured."""
    seen = []

    async def deliver(runtime, record):
        seen.append((runtime.writer.service_name, runtime.strict))

    monkeypatch.setattr(ar, "_deliver", deliver)
    await ar.audit(AuditEventType.PHI_READ, actor_id="synthetic", actor_type="service", action="GET /x",
                   outcome=AuditOutcome.SUCCESS, resource_type="test")
    return seen[0] if seen else None


async def test_audit_writes_in_the_name_of_the_started_service(fakes, monkeypatch):
    assert await _written_by(monkeypatch) is None
    rt = await start_service_runtime(FastAPI(), _spec("production", service_name="notification-service"))
    assert (await rt.evaluate_readiness()).checks["audit"].ok
    assert await _written_by(monkeypatch) == ("notification-service", True)
    await stop_service_runtime(rt)


BAD_SETTINGS = {
    "missing key": {KEY: None},
    "blank key": {KEY: "  "},
    "short key": {KEY: "Synthetic-short-key"},
    "malformed retired keys": {RETIRED: '["synthetic-retired-value"'},
    "short retired key": {RETIRED: '["synthetic-retired-value"]'},
}


@pytest.mark.parametrize("case", BAD_SETTINGS)
@pytest.mark.parametrize("env", ["development", "staging"])
async def test_bad_settings_name_the_variable_and_leak_no_value(fakes, monkeypatch, tmp_path, capsys, env, case):
    monkeypatch.chdir(tmp_path)  # AuditSettings also reads .env from the working directory
    monkeypatch.setattr(bs, "configure_service_logging", real_configure_logging)
    for name, value in BAD_SETTINGS[case].items():
        monkeypatch.delenv(name) if value is None else monkeypatch.setenv(name, value)
    text = ""
    if env == "staging":
        with pytest.raises(StartupDependencyError) as exc:
            await start_service_runtime(FastAPI(), _spec(env))
        assert (exc.value.component, exc.value.reason) == ("audit", "AuditConfigError")
        text = "".join(traceback.format_exception(exc.value))
    else:
        rt = await start_service_runtime(FastAPI(), _spec(env))
        assert (await rt.evaluate_readiness()).checks["audit"].detail == "AuditConfigError"
        await stop_service_runtime(rt)
    captured = capsys.readouterr()
    lines = [json.loads(line) for line in captured.out.splitlines() if line.startswith("{")]
    [refused] = [line for line in lines if line["event"] == "audit_config_refused"]
    assert next(iter(BAD_SETTINGS[case])) in refused["reason"]  # it tells the operator what to repair
    failed = {"development": "runtime_component_degraded", "staging": "runtime_component_failed"}[env]
    assert any(line["event"] == failed and line["component"] == "audit" for line in lines)
    for value in filter(str.strip, filter(None, BAD_SETTINGS[case].values())):
        assert "ynthetic" in value and "ynthetic" not in text + captured.out + captured.err


@pytest.mark.parametrize("env", ["development", "production"])
async def test_an_unexpected_audit_error_is_reported_by_class_only(fakes, monkeypatch, capsys, env):
    monkeypatch.setattr(bs, "configure_service_logging", real_configure_logging)
    _stub(monkeypatch, ValueError("Sentinel-key-0x91"))
    text = ""
    if env == "production":
        with pytest.raises(StartupDependencyError) as exc:
            await start_service_runtime(FastAPI(), _spec(env))
        assert (exc.value.component, exc.value.reason) == ("audit", "ValueError")
        text = "".join(traceback.format_exception(exc.value))
    else:
        rt = await start_service_runtime(FastAPI(), _spec(env))
        assert (await rt.evaluate_readiness()).checks["audit"].detail == "ValueError"
        await stop_service_runtime(rt)
    captured = capsys.readouterr()
    assert '"component": "audit"' in captured.out
    assert "Sentinel-key-0x91" not in text + captured.out + captured.err


def test_dev_without_a_key_serves_and_answers_ready_503(fakes, monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv(KEY)
    spec = _spec("development")

    @asynccontextmanager
    async def lifespan(app):
        async with service_runtime(app, spec):
            yield

    with TestClient(create_service_app(spec, lifespan=lifespan, routers=[], title="t")) as client:
        assert client.get("/live").status_code == 200
        ready = client.get("/ready")
        assert ready.status_code == 503
        assert ready.json()["checks"]["audit"]["ok"] is False


# ------------------------------------------------------------- every audited service, on the dev defaults


def _main_files(flag):
    return {main.parts[-3].replace("_", "-"): text for main in (REPO / "services").glob("*/src/main.py")
            if flag in (text := main.read_text(encoding="utf-8"))}


AUDITED = sorted(_main_files("audited=True,"))


def test_every_service_but_analytics_is_audited_and_has_postgres():
    assert len(AUDITED) == 8 and set(_main_files("audited=False,")) == {"analytics-service"}
    assert set(AUDITED) <= set(_main_files("uses_postgres=True,"))


def _compose(name):
    return load_compose_yaml((REPO / name).read_text(encoding="utf-8"))


def _dev_defaults(service):
    """What the service gets from docker-compose.yml when the operator sets nothing."""
    compose = _compose("docker-compose.yml")
    env, defaults = compose["services"][service]["environment"], {}
    for name in (KEY, RETIRED):
        assert env[f"{name}_FILE"] == f"/run/secrets/{name}", name
        match = re.fullmatch(rf"\$\{{{name}:-(.*)\}}", compose["configs"][name]["content"].removesuffix("\n"))
        assert match, name
        defaults[name] = match.group(1)
    return defaults


@pytest.mark.parametrize("service", AUDITED)
async def test_compose_dev_defaults_give_every_audited_service_a_trail(fakes, monkeypatch, service):
    for name, value in _dev_defaults(service).items():
        monkeypatch.setenv(name, value)
    rt = await start_service_runtime(FastAPI(), _spec("development", service_name=service))
    report = await rt.evaluate_readiness()
    assert report.checks["audit"].ok and report.ready
    await stop_service_runtime(rt)


def test_the_dev_key_says_what_it_is_and_matches_the_registry():
    default = _dev_defaults("user-service")[KEY]
    [row] = [row for row in load_registry() if row.name == KEY]
    assert row.dev_default == default and row.required_in_strict
    assert default.startswith("dev-only-insecure-") and len(default) >= ar.MIN_KEY_BYTES


@pytest.mark.parametrize("env", ["staging", "production"])
def test_strict_refuses_the_dev_key(monkeypatch, strict_secrets, env):
    value = _dev_defaults("user-service")[KEY]
    monkeypatch.setenv("ENVIRONMENT", env)
    monkeypatch.setenv(KEY, secrets.token_urlsafe(48))
    monkeypatch.setenv(f"{KEY}_FILE", f"/run/secrets/{KEY}")
    ProductionGuards.assert_startup(env, required_vars=(KEY,))  # a random value passes
    monkeypatch.setenv(KEY, value)
    with pytest.raises(ProductionSecurityError) as exc:
        ProductionGuards.assert_startup(env, required_vars=(KEY,))
    # refused twice: by its own list and among the known values of WS-04.11
    [forbidden, known] = exc.value.violations
    for violation in (forbidden, known):
        assert violation.startswith(f"{KEY} ") and "development" in violation
    assert value and value not in str(exc.value)
    assert _compose("docker-compose.prod.yml")["configs"][KEY] == {
        "file": f"${{SOLACE_SECRETS_DIR:?SOLACE_SECRETS_DIR must be set}}/{KEY}"}


# ------------------------------------------------------------- real PostgreSQL


@pytest.mark.realinfra
@pytest.mark.asyncio(loop_scope="session")
async def test_a_strict_start_gives_a_trail_that_verifies(pg_migrated, fakes, monkeypatch):  # noqa: F811
    db = await pg_migrated.create_database(f"audit0410_{uuid.uuid4().hex[:8]}")

    async def get_pool(name="default"):
        return db.app_pool

    monkeypatch.setattr(ds.ConnectionPoolManager, "get_pool", get_pool)
    monkeypatch.setattr(ds, "_schema_head_check", REAL_SCHEMA_HEAD_CHECK)
    for service in ("user-service", "notification-service"):
        rt = await start_service_runtime(FastAPI(), _spec("production", service_name=service))
        assert (await rt.evaluate_readiness()).ready
        await ar.audit(AuditEventType.PHI_READ, actor_id="synthetic", actor_type="service", action="GET /x",
                       outcome=AuditOutcome.SUCCESS, resource_type="test")
        result = await ar.verify_chain()
        await stop_service_runtime(rt)
    assert (result.ok, result.checked) == (True, 2)
    rows = await db.superuser_fetch("SELECT writer_service FROM audit_events ORDER BY chain_seq")
    assert [row["writer_service"] for row in rows] == ["user-service", "notification-service"]
