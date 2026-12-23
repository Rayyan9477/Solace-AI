"""MVP-186: the runtime gives every service the one shared revocation store, and takes it back at the stop."""
import pytest
from fastapi import FastAPI

from solace_infrastructure.runtime import (
    ServiceRuntimeSpec,
    StartupDependencyError,
    start_service_runtime,
    stop_service_runtime,
)
from solace_infrastructure.runtime import bootstrap as bs
from solace_security import middleware as mw
from solace_security.auth import InMemoryTokenBlacklist, RedisTokenBlacklist


def _spec(env="development", **overrides):
    fields = {"uses_postgres": False, "uses_redis": True, **overrides}
    return ServiceRuntimeSpec(service_name="memory-service", environment=env, **fields)


@pytest.fixture(autouse=True)
def _no_store_left_behind(monkeypatch):
    monkeypatch.setenv("ENVIRONMENT", "development")
    monkeypatch.delenv("AUTH_BLACKLIST_BACKEND", raising=False)
    yield
    mw.configure_token_blacklist(None)


async def test_the_runtime_shares_its_redis_with_the_revocation_check(fakes, calls):
    runtime = await start_service_runtime(FastAPI(), _spec())
    shared = mw._get_jwt_manager()._blacklist
    assert isinstance(shared, RedisTokenBlacklist) and shared._redis is runtime.redis

    async def _still_shared():
        calls.append(mw._get_jwt_manager()._blacklist is shared)

    runtime.register_shutdown("service_closer", _still_shared)
    await stop_service_runtime(runtime)
    assert calls[-2:] == [True, "redis.aclose"]  # a service's own closers still have the store
    assert mw._get_jwt_manager()._blacklist is not shared


async def test_a_service_that_is_strict_by_its_own_variable_refuses_a_memory_store(fakes, monkeypatch):
    monkeypatch.setenv("AUTH_BLACKLIST_BACKEND", "memory")
    with pytest.raises(StartupDependencyError) as exc:
        await start_service_runtime(FastAPI(), _spec("staging"))
    assert exc.value.component == "token_revocation"
    assert "AUTH_BLACKLIST_BACKEND" in exc.value.reason


async def test_strict_refuses_a_service_without_redis_and_without_redis_url(fakes, monkeypatch):
    monkeypatch.delenv("REDIS_URL")
    with pytest.raises(StartupDependencyError) as exc:
        await start_service_runtime(FastAPI(), _spec("production", uses_redis=False))
    assert exc.value.component == "token_revocation" and "REDIS_URL" in exc.value.reason


async def test_development_boots_without_redis(fakes, monkeypatch):
    monkeypatch.delenv("REDIS_URL")
    runtime = await start_service_runtime(FastAPI(), _spec(uses_redis=False))
    assert isinstance(mw._get_jwt_manager()._blacklist, InMemoryTokenBlacklist)
    await stop_service_runtime(runtime)


async def test_a_failed_start_up_leaves_no_store_configured(fakes, monkeypatch):
    def _fail(*args):
        assert mw._configured_blacklist is not None
        raise RuntimeError("synthetic start-up failure")

    monkeypatch.setattr(bs, "_start_readiness_refresher", _fail)  # the step after the store
    with pytest.raises(RuntimeError, match="synthetic"):
        await start_service_runtime(FastAPI(), _spec())
    assert mw._configured_blacklist is None
