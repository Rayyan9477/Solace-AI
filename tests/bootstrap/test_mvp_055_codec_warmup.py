"""Supports MVP-055: PHI services load the codec at startup; strict key errors are fatal."""
import json
import re
import secrets
import traceback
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
from solace_infrastructure.runtime.logging import (
    configure_service_logging as real_configure_logging,
)
from solace_security.phi_codec import PHICodec, PHIConfigError, reset_phi_codec
from solace_security.production_guards import ProductionGuards, ProductionSecurityError
from solace_testing.realinfra import load_compose_yaml

# `calls` and `fakes` come from tests/bootstrap/conftest.py (WS-04.4)

REPO = Path(__file__).resolve().parents[2]
KEY, SALT, KEY_ID, RETIRED = ("ENCRYPTION_MASTER_KEY", "ENCRYPTION_SEARCH_HASH_SALT", "ENCRYPTION_KEY_ID",
                              "ENCRYPTION_RETIRED_KEYS_JSON")


def _spec(env, phi=True, **kw):
    return ServiceRuntimeSpec(service_name="therapy-service", environment=env, uses_postgres=True, uses_redis=True,
                              handles_phi=phi, **kw)


async def test_codec_loaded_once_for_phi_services(fakes, monkeypatch):
    sentinel, seen = object(), []
    monkeypatch.setattr(bs, "get_phi_codec", lambda **kw: seen.append(1) or sentinel)
    rt = await start_service_runtime(FastAPI(), _spec("production"))
    assert rt.phi_codec is sentinel and seen == [1]
    check = (await rt.evaluate_readiness()).checks["phi_codec"]
    assert check.ok and check.critical
    await stop_service_runtime(rt)


async def test_codec_not_loaded_without_phi(fakes, monkeypatch):
    monkeypatch.setattr(bs, "get_phi_codec", lambda **kw: pytest.fail("the codec was loaded"))
    rt = await start_service_runtime(FastAPI(), _spec("production", phi=False))
    assert rt.phi_codec is None
    assert "phi_codec" not in (await rt.evaluate_readiness()).checks
    await stop_service_runtime(rt)


async def test_strict_codec_error_is_fatal(fakes, monkeypatch):
    def bad(**kw):
        raise bs.PHIConfigError("ENCRYPTION_MASTER_KEY invalid")
    monkeypatch.setattr(bs, "get_phi_codec", bad)
    with pytest.raises(StartupDependencyError) as exc:
        await start_service_runtime(FastAPI(), _spec("staging"))
    assert exc.value.component == "phi_codec"


async def test_dev_codec_error_degrades_ready(fakes, monkeypatch):
    def bad(**kw):
        raise bs.PHIConfigError("missing")
    monkeypatch.setattr(bs, "get_phi_codec", bad)
    rt = await start_service_runtime(FastAPI(), _spec("development"))
    report = await rt.evaluate_readiness()
    assert report.checks["phi_codec"].ok is False and report.ready is False
    assert rt.phi_codec is None and report.checks["phi_codec"].detail == "PHIConfigError"
    await stop_service_runtime(rt)


@pytest.mark.parametrize("own, bare, strict", [
    ("staging", "development", True), ("development", "production", True), ("development", "development", False),
])
async def test_codec_gets_the_services_own_strictness(fakes, monkeypatch, own, bare, strict):
    seen = []
    monkeypatch.setenv("ENVIRONMENT", bare)
    monkeypatch.setattr(bs, "get_phi_codec", lambda **kw: seen.append(kw) or object())
    rt = await start_service_runtime(FastAPI(), _spec(own))
    assert seen == [{"strict": strict}]
    await stop_service_runtime(rt)


async def test_codec_loads_after_the_datastores_and_before_anything_that_consumes(fakes, calls, monkeypatch):
    real_tokens = bs.start_service_tokens
    monkeypatch.setattr(bs, "get_phi_codec", lambda **kw: calls.append("codec") or object())
    monkeypatch.setattr(bs, "start_service_tokens", lambda *a: calls.append("tokens") or real_tokens(*a))

    async def no_plane(spec, runtime):
        calls.append("plane")

    monkeypatch.setattr(bs, "_start_event_plane", no_plane)
    rt = await start_service_runtime(FastAPI(), _spec("production", event_plane="publish_consume"))
    steps = [c for c in calls if c in ("get_pool:default", "redis.ping", "codec", "tokens", "plane")]
    assert steps == ["get_pool:default", "redis.ping", "codec", "tokens", "plane"]
    await stop_service_runtime(rt)


async def test_a_refused_codec_starts_no_consumer_and_closes_the_datastores(fakes, calls, monkeypatch):
    monkeypatch.setenv(SALT, "too-short")
    monkeypatch.setattr(bs, "start_service_tokens", lambda *a: pytest.fail("tokens were started"))
    monkeypatch.setattr(bs, "start_service_event_plane", lambda *a, **k: pytest.fail("the plane was started"))
    app = FastAPI()
    with pytest.raises(StartupDependencyError) as exc:
        await start_service_runtime(app, _spec("production", event_plane="publish_consume"))
    assert exc.value.component == "phi_codec"
    assert calls[-2:] == ["redis.aclose", "pg.close_all"] and not hasattr(app.state, "runtime")


# ------------------------------------------------------------- the real codec, from ENCRYPTION_*


async def test_the_real_codec_is_warm_and_ready_names_only_the_key_id(fakes, monkeypatch):
    key = secrets.token_hex(32)
    monkeypatch.setenv(KEY, key)
    monkeypatch.setenv(KEY_ID, "k7")
    rt = await start_service_runtime(FastAPI(), _spec("production"))
    assert isinstance(rt.phi_codec, PHICodec)
    stored = rt.phi_codec.encrypt("synthetic note", field="notes.body", owner_id="owner-1")
    assert stored.startswith("enc:v1:k7:")
    check = (await rt.evaluate_readiness()).checks["phi_codec"]
    assert (check.ok, check.detail) == (True, "k7")
    await stop_service_runtime(rt)


BAD_SETTINGS = {
    "missing master key": {KEY: None},
    "blank master key": {KEY: ""},
    "raw 32-character key in strict": {KEY: "Synthetic-raw-key-0123456789-abc"},
    "malformed master key": {KEY: "synthetic-malformed-key-value"},
    "short salt in strict": {SALT: "short-salt"},
    "invalid key id": {KEY_ID: "bad:key:id:synthetic"},
    "malformed retired map": {RETIRED: '{"k0": "synthetic-retired-value"'},
    "retired map with a bad key": {RETIRED: '{"k0": "synthetic-retired-value"}'},
}


@pytest.mark.parametrize("case", BAD_SETTINGS)
async def test_strict_bad_settings_stop_the_service_and_leak_no_value(fakes, monkeypatch, tmp_path, capsys, case):
    monkeypatch.chdir(tmp_path)  # EncryptionSettings also reads .env from the working directory
    monkeypatch.setattr(bs, "configure_service_logging", real_configure_logging)
    for name, value in BAD_SETTINGS[case].items():
        if value is None:
            monkeypatch.delenv(name)
        else:
            monkeypatch.setenv(name, value)
    with pytest.raises(StartupDependencyError) as exc:
        await start_service_runtime(FastAPI(), _spec("staging"))
    assert (exc.value.component, exc.value.reason) == ("phi_codec", "PHIConfigError")
    captured = capsys.readouterr()
    lines = [json.loads(line) for line in captured.out.splitlines() if line.startswith("{")]
    [refused] = [line for line in lines if line["event"] == "phi_codec_config_refused"]
    assert "ENCRYPTION_" in refused["reason"]  # it tells the operator what to repair
    assert any(line["event"] == "runtime_component_failed" and line["component"] == "phi_codec" for line in lines)
    rendered = "".join(traceback.format_exception(exc.value))
    for value in filter(None, BAD_SETTINGS[case].values()):
        for text in (rendered, captured.out, captured.err):
            assert value not in text


@pytest.mark.parametrize("env", ["development", "production"])
async def test_an_unexpected_codec_error_is_reported_by_class_only(fakes, monkeypatch, capsys, env):
    def bad(**kw):
        raise ValueError("Sentinel-key-0x51")
    monkeypatch.setattr(bs, "configure_service_logging", real_configure_logging)
    monkeypatch.setattr(bs, "get_phi_codec", bad)
    text = ""
    if env == "production":
        with pytest.raises(StartupDependencyError) as exc:
            await start_service_runtime(FastAPI(), _spec(env))
        assert (exc.value.component, exc.value.reason) == ("phi_codec", "ValueError")
        text = "".join(traceback.format_exception(exc.value))
    else:
        rt = await start_service_runtime(FastAPI(), _spec(env))
        check = (await rt.evaluate_readiness()).checks["phi_codec"]
        assert (check.ok, check.detail) == (False, "ValueError")
        await stop_service_runtime(rt)
    captured = capsys.readouterr()
    assert "phi_codec" in captured.out
    assert "Sentinel-key-0x51" not in text + captured.out + captured.err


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
        assert ready.json()["checks"]["phi_codec"]["ok"] is False


# ------------------------------------------------------------- the dev defaults (docker-compose.yml)


def _phi_services():
    names = sorted(main.parts[-3].replace("_", "-") for main in (REPO / "services").glob("*/src/main.py")
                   if "handles_phi=True," in main.read_text(encoding="utf-8"))
    assert len(names) == 7, names
    return names


def _compose(name):
    return load_compose_yaml((REPO / name).read_text(encoding="utf-8"))


def _dev_defaults(service):
    """What the service gets from docker-compose.yml when the operator sets nothing."""
    compose = _compose("docker-compose.yml")
    env, defaults = compose["services"][service]["environment"], {}
    for name in (KEY, SALT, KEY_ID, RETIRED):
        text = env.get(name)
        if text is None:   # a secret is a file (WS-03.7); its content is the config of its name
            assert env[f"{name}_FILE"] == f"/run/secrets/{name}", name
            text = compose["configs"][name]["content"].removesuffix("\n")
        match = re.fullmatch(rf"\$\{{{name}:-(.*)\}}", text)
        assert match, name
        defaults[name] = match.group(1)
    return defaults


@pytest.mark.parametrize("service", _phi_services())
async def test_compose_dev_defaults_give_every_phi_service_a_codec(fakes, monkeypatch, service):
    for name, value in _dev_defaults(service).items():
        monkeypatch.setenv(name, value)
    rt = await start_service_runtime(FastAPI(), _spec("development"))
    report = await rt.evaluate_readiness()
    assert report.ready and report.checks["phi_codec"].detail == "k1"
    await stop_service_runtime(rt)


def test_dev_defaults_say_what_they_are_and_match_the_registry():
    defaults = _dev_defaults("safety-service")
    rows = {row.name: row.dev_default for row in load_registry() if row.name in (KEY, SALT)}
    assert rows == {name: defaults[name] for name in (KEY, SALT)}
    assert all(value.startswith("dev-only-insecure-") for value in rows.values())
    assert len(defaults[SALT].encode()) >= 16


@pytest.mark.parametrize("name", [KEY, SALT])
def test_strict_refuses_each_dev_default(monkeypatch, strict_secrets, name):
    value = _dev_defaults("safety-service")[name]
    monkeypatch.setenv("ENVIRONMENT", "production")
    ProductionGuards.assert_startup("production", required_vars=(KEY, SALT))  # the random values pass
    monkeypatch.setenv(name, value)
    with pytest.raises(ProductionSecurityError) as exc:
        ProductionGuards.assert_startup("production", required_vars=(KEY, SALT))
    # Forbidden by value, not only by the master key's strict format.
    assert any(v.startswith(f"{name} ") and "development" in v for v in exc.value.violations), exc.value.violations
    assert value not in str(exc.value)
    # strict replaces the default by a host file and has no fallback for it
    assert _compose("docker-compose.prod.yml")["configs"][name] == {
        "file": f"${{SOLACE_SECRETS_DIR:?SOLACE_SECRETS_DIR must be set}}/{name}"}


def test_no_default_key_lives_in_the_settings_code(monkeypatch, tmp_path):
    """A missing key stays visible: only compose supplies the dev value."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv(KEY, raising=False)
    reset_phi_codec()
    with pytest.raises(PHIConfigError):
        bs.get_phi_codec(strict=False)
    reset_phi_codec()
