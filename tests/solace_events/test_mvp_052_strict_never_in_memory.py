"""MVP-052 (WS-06.8): staging and production never run on an in-memory outbox or dead-letter store, or a mock broker."""
from __future__ import annotations

import pytest

from solace_events._env import is_strict_env
from solace_events.dead_letter import DeadLetterStore, create_dead_letter_handler
from solace_events.errors import EventPlaneConfigError
from solace_events.publisher import InMemoryOutboxStore, create_publisher

STRICT = ["staging", "production"]


@pytest.mark.parametrize("env", STRICT)
def test_mvp_052_create_publisher_refuses_in_memory_outbox_in_strict(monkeypatch, env):
    monkeypatch.setenv("ENVIRONMENT", env)
    with pytest.raises(EventPlaneConfigError):
        create_publisher(use_mock=False, postgres_pool=None, source_service="safety-service")


@pytest.mark.parametrize("env", STRICT)
def test_mvp_052_create_publisher_refuses_every_way_around_a_durable_store_in_strict(monkeypatch, env):
    monkeypatch.setenv("ENVIRONMENT", env)
    pool = object()  # the factory does no I/O
    refused = [
        {"use_mock": True, "postgres_pool": pool},
        {"use_outbox": False},
        {"use_outbox": False, "postgres_pool": pool},
        {"outbox_store": InMemoryOutboxStore()},
        {"outbox_store": InMemoryOutboxStore(), "postgres_pool": pool},
        {"dlq_store": DeadLetterStore(), "postgres_pool": pool},
        {"outbox_store": _DurableStore()},  # no dead-letter store at all
    ]
    for kwargs in refused:
        with pytest.raises(EventPlaneConfigError):
            create_publisher(source_service="safety-service", **kwargs)
    create_publisher(source_service="safety-service", postgres_pool=pool)
    create_publisher(source_service="safety-service", outbox_store=_DurableStore(), dlq_store=_DurableStore())


class _DurableStore:
    """Any store that is not one of the in-memory ones."""


@pytest.mark.parametrize("env", STRICT)
def test_mvp_052_create_dead_letter_handler_refuses_in_memory_dlq_in_strict(monkeypatch, env):
    monkeypatch.setenv("ENVIRONMENT", env)
    with pytest.raises(EventPlaneConfigError):
        create_dead_letter_handler("solace-group-notifications", postgres_pool=None)
    with pytest.raises(EventPlaneConfigError):
        create_dead_letter_handler("solace-group-notifications", store=DeadLetterStore())
    store = _DurableStore()
    assert create_dead_letter_handler("solace-group-notifications", store=store).store is store


@pytest.mark.parametrize("env", ["development", "test"])
def test_mvp_052_development_and_test_still_run_in_memory(monkeypatch, env):
    monkeypatch.setenv("ENVIRONMENT", env)
    assert isinstance(create_publisher(use_mock=True)._outbox_store, InMemoryOutboxStore)
    assert isinstance(create_dead_letter_handler("g").store, DeadLetterStore)


@pytest.mark.parametrize("env,strict", [("development", False), ("test", False), ("staging", True), ("production", True),
                                        ("PRODUCTION", True), (" production ", True), ("Staging\n", True), ("", False)])
def test_mvp_052_strict_parity_with_runtime(monkeypatch, env, strict):
    from solace_infrastructure.runtime import is_strict_environment
    assert is_strict_env(env) is strict is is_strict_environment(env)
    monkeypatch.setenv("ENVIRONMENT", env)
    assert is_strict_env() is strict is is_strict_environment()


def test_mvp_052_no_environment_is_development(monkeypatch):
    monkeypatch.delenv("ENVIRONMENT", raising=False)
    assert is_strict_env() is False
