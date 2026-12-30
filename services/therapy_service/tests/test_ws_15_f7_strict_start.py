"""WS-15.F7: what a strict start of the therapy service refuses, and what it says of a setting that nobody reads.

Strict is a service whose own environment or whose bare ``ENVIRONMENT`` is staging or production.
"""
from __future__ import annotations

from contextlib import asynccontextmanager
from types import SimpleNamespace

import fakeredis.aioredis
import pytest
from fastapi import FastAPI
from structlog.testing import capture_logs

from services.shared.infrastructure import UnifiedLLMClient
from services.therapy_service.src import main
from services.therapy_service.src.infrastructure import event_bridge
from services.therapy_service.src.infrastructure import repository as repository_module
from services.therapy_service.src.infrastructure.repository import create_unit_of_work
from services.therapy_service.tests.runtime_fakes import (
    CapturingPublisher,
    fake_runtime,
    synthetic_codec,
)
from solace_clinical import screen_text
from solace_infrastructure.runtime import StartupDependencyError

FLAG = "THERAPY_KAFKA_ENABLED"
each_strict = pytest.mark.parametrize(("own", "bare"), [
    ("production", "production"), ("staging", "test"), ("development", "production")],
    ids=["both", "own", "bare"])


@pytest.fixture(scope="module", autouse=True)
def _warm_lexicon() -> None:
    screen_text("warm up")


@pytest.fixture
def environment(monkeypatch):
    def _set(own: str, bare: str) -> None:
        monkeypatch.setenv("THERAPY_ENVIRONMENT", own)
        monkeypatch.setenv("ENVIRONMENT", bare)
        monkeypatch.setenv("SERVICE_MEMORY_SERVICE_URL", "http://memory-service:8005")
    return _set


def _runtime(own: str, **parts):
    parts.setdefault("redis", fakeredis.aioredis.FakeRedis(decode_responses=True))
    return fake_runtime(event_plane=CapturingPublisher(), environment=own, phi_codec=synthetic_codec(), **parts)


# ---- The erasure (AUD-WS-15-3) ----

@each_strict
@pytest.mark.parametrize("missing", ["treatment_plans", "sessions", "outcomes"])
async def test_a_strict_start_without_a_repository_that_can_erase_is_refused(
        monkeypatch, environment, own, bare, missing) -> None:
    unit_of_work = create_unit_of_work("memory")
    environment(own, bare)

    async def _no_provider(self) -> None:
        """A strict client asks for Bedrock."""
    monkeypatch.setattr(UnifiedLLMClient, "initialize", _no_provider)
    for name in {"treatment_plans", "sessions", "outcomes"} - {missing}:
        setattr(unit_of_work, name, SimpleNamespace(delete_user_data=None))
    setattr(unit_of_work, missing, object())
    monkeypatch.setattr(repository_module, "create_unit_of_work", lambda **kwargs: unit_of_work)
    with pytest.raises(StartupDependencyError, match="gdpr_erasure"):
        await main.build_therapy_components(_runtime(own), main.TherapyServiceAppSettings())


@each_strict
async def test_a_strict_start_without_redis_is_refused(environment, own, bare) -> None:
    environment(own, bare)
    with pytest.raises(StartupDependencyError, match="REDIS_URL"):
        await main.build_therapy_components(_runtime(own, redis=None), main.TherapyServiceAppSettings())


# ---- THERAPY_KAFKA_ENABLED (AUD-WS-06-2) ----

@pytest.mark.parametrize("value", ["false", "0", "nonsense"])
def test_the_old_flag_switches_no_events_off(monkeypatch, value) -> None:
    """The event plane reads EVENTS_ENABLED only: with the old flag the plane ran and this service gave it no events."""
    monkeypatch.delenv("EVENTS_ENABLED", raising=False)
    monkeypatch.setenv(FLAG, value)
    assert main.TherapyServiceAppSettings().events_enabled is True
    monkeypatch.setenv("EVENTS_ENABLED", "false")
    monkeypatch.setenv(FLAG, "true")
    assert main.TherapyServiceAppSettings().events_enabled is False


async def _start(monkeypatch) -> list[dict]:
    """Run the lifespan without its parts; returns what it logs."""
    @asynccontextmanager
    async def _bracket(app, spec):
        yield fake_runtime()

    async def _components(runtime, settings):
        return SimpleNamespace(orchestrator=object(), llm_client=object(), event_bus=object(), session_store=None,
                               crisis_retrier=None)

    async def _bridge(**kwargs):
        return object()
    monkeypatch.setattr(main, "service_runtime", _bracket)
    monkeypatch.setattr(main, "build_therapy_components", _components)
    monkeypatch.setattr(event_bridge, "initialize_event_bridge", _bridge)
    with capture_logs() as logs:
        async with main.lifespan(FastAPI()):
            pass
    return logs


@each_strict
@pytest.mark.parametrize("value", ["true", "false", ""])
async def test_a_strict_start_says_that_the_old_flag_is_still_set(monkeypatch, environment, own, bare, value) -> None:
    """It is no reason to refuse the start: the compose file still sets it (WS-12.13)."""
    environment(own, bare)
    monkeypatch.setenv(FLAG, value)
    [entry] = [e for e in await _start(monkeypatch) if e["event"] == "therapy_ignores_setting"]
    assert (entry["log_level"], entry["variable"]) == ("warning", FLAG) and "EVENTS_ENABLED" in entry["hint"]


@pytest.mark.parametrize(("own", "bare", "is_set"), [("production", "production", False), ("development", "test", True)])
async def test_nothing_is_said_without_the_flag_or_outside_strict(monkeypatch, environment, own, bare, is_set) -> None:
    environment(own, bare)
    monkeypatch.delenv(FLAG, raising=False)
    if is_set:
        monkeypatch.setenv(FLAG, "true")
    assert "therapy_ignores_setting" not in {e["event"] for e in await _start(monkeypatch)}


async def test_events_cannot_be_disabled_under_a_strict_bare_environment(monkeypatch, environment) -> None:
    environment("development", "production")
    monkeypatch.setenv("EVENTS_ENABLED", "false")
    with pytest.raises(StartupDependencyError, match="cannot be disabled"):
        await _start(monkeypatch)
