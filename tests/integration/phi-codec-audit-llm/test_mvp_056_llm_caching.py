"""MVP-056: Portkey caching is off by default, never semantic and never shared across users."""
from __future__ import annotations

import json
from types import SimpleNamespace

import pytest
from pydantic import SecretStr

from services.shared.infrastructure import llm_client
from services.shared.infrastructure.llm_client import LLMClientSettings, UnifiedLLMClient


@pytest.fixture(autouse=True)
def _env(monkeypatch):
    for name in ("LLM_ENABLE_CACHING", "LLM_CACHE_MODE", "LLM_PROVIDER"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("ENVIRONMENT", "test")


def test_mvp_056_caching_off_by_default():
    settings = LLMClientSettings(_env_file=None)
    assert settings.enable_caching is False
    assert settings.cache_mode == "simple"
    assert "cache" not in UnifiedLLMClient(settings)._build_portkey_config()


def test_mvp_056_semantic_cache_rejected():
    with pytest.raises(ValueError, match="semantic"):
        LLMClientSettings(_env_file=None, enable_caching=True, cache_mode="semantic")


@pytest.mark.parametrize("env", ["staging", "production"])
def test_mvp_056_caching_refused_in_strict(monkeypatch, env):
    monkeypatch.setenv("ENVIRONMENT", env)
    with pytest.raises(ValueError, match="LLM_ENABLE_CACHING"):
        LLMClientSettings(_env_file=None, enable_caching=True, cache_mode="simple")


def test_mvp_056_caching_refused_with_bedrock():
    with pytest.raises(ValueError, match="LLM_ENABLE_CACHING"):
        LLMClientSettings(_env_file=None, provider="bedrock", enable_caching=True, cache_mode="simple")


async def test_mvp_056_cache_namespace_is_per_user():
    created = []

    def factory(**kwargs):
        created.append(kwargs)

        async def create(**_request):
            content = f"r:{kwargs.get('cache_namespace')}"
            return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=content), finish_reason="stop")])

        return SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))

    settings = LLMClientSettings(
        _env_file=None, portkey_api_key=SecretStr("pk-test"), enable_caching=True, cache_mode="simple"
    )
    client = UnifiedLLMClient(settings, client_factory=factory)
    await client.initialize()
    a = await client.generate(system_prompt="s", user_message="hi", service_name="t", metadata={"user_id": "user-a"})
    b = await client.generate(system_prompt="s", user_message="hi", service_name="t", metadata={"user_id": "user-b"})
    anon = await client.generate(system_prompt="s", user_message="hi", service_name="t")
    assert (a, b, anon) == ("r:solace:user:user-a", "r:solace:user:user-b", "r:None")
    namespaced = [kw for kw in created if kw.get("cache_namespace")]
    assert {kw["cache_namespace"] for kw in namespaced} == {"solace:user:user-a", "solace:user:user-b"}
    assert all(kw["config"]["cache"] == {"mode": "simple"} for kw in namespaced)
    assert all("cache" not in kw["config"] for kw in created if not kw.get("cache_namespace"))


def _recording_factory(created, closed):
    def factory(**kwargs):
        ns = kwargs.get("cache_namespace")

        async def create(**_request):
            return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=f"r:{ns}"), finish_reason="stop")])

        async def close():
            closed.append(ns)

        client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)), close=close)
        created.append(kwargs)
        return client

    return factory


def _caching_client(factory, **overrides):
    settings = LLMClientSettings(
        _env_file=None,
        portkey_api_key=SecretStr("pk-test"),
        enable_caching=True,
        cache_mode="simple",
        **overrides,
    )
    return UnifiedLLMClient(settings, client_factory=factory)


async def test_mvp_056_namespaced_client_reused_and_blank_user_is_uncached():
    created, closed = [], []
    client = _caching_client(_recording_factory(created, closed))
    await client.initialize()
    for user_id in ("user-a", "user-a", "", "   ", None):
        await client.generate(system_prompt="s", user_message="hi", service_name="t", metadata={"user_id": user_id})
    await client.generate(system_prompt="s", user_message="hi", service_name="t", metadata={"request_id": "r-1"})
    assert [kw.get("cache_namespace") for kw in created] == [None, "solace:user:user-a"]
    assert all(kw["api_key"] == "pk-test" for kw in created)
    assert len({kw["base_url"] for kw in created}) == 1


async def test_mvp_056_caching_disabled_never_builds_namespaced_clients():
    created, closed = [], []
    settings = LLMClientSettings(_env_file=None, portkey_api_key=SecretStr("pk-test"))
    client = UnifiedLLMClient(settings, client_factory=_recording_factory(created, closed))
    await client.initialize()
    text = await client.generate(system_prompt="s", user_message="hi", service_name="t", metadata={"user_id": "user-a"})
    assert text == "r:None"
    assert [kw.get("cache_namespace") for kw in created] == [None]
    assert "cache" not in created[0]["config"]


async def test_mvp_056_namespace_lru_is_bounded_at_256():
    created, closed = [], []
    client = _caching_client(_recording_factory(created, closed))
    await client.initialize()
    for i in range(257):
        await client.generate(system_prompt="s", user_message="hi", service_name="t", metadata={"user_id": f"u{i}"})
    assert len(client._namespaced_clients) == 256
    assert "solace:user:u0" not in client._namespaced_clients
    assert "solace:user:u256" in client._namespaced_clients
    # u0 was evicted, so its next request builds a fresh namespaced client
    before = len(created)
    await client.generate(system_prompt="s", user_message="hi", service_name="t", metadata={"user_id": "u0"})
    assert len(created) == before + 1 and created[-1]["cache_namespace"] == "solace:user:u0"
    assert len(client._namespaced_clients) == 256


async def test_mvp_056_shutdown_closes_namespaced_clients():
    created, closed = [], []
    client = _caching_client(_recording_factory(created, closed))
    await client.initialize()
    await client.generate(system_prompt="s", user_message="hi", service_name="t", metadata={"user_id": "user-a"})
    await client.shutdown()
    assert sorted(closed, key=str) == sorted([None, "solace:user:user-a"], key=str)
    assert len(client._namespaced_clients) == 0


def _portkey_headers(client):
    """The Portkey gateway headers the real AsyncPortkey sends, with the JSON config decoded."""
    headers = dict(client.custom_headers)
    return headers.get("x-portkey-cache-namespace"), json.loads(headers["x-portkey-config"])


async def test_mvp_056_default_factory_forwards_cache_namespace_header():
    # IF-15: the real factory must turn cache_namespace into the gateway header; the
    # cache itself travels separately in x-portkey-config, so a dropped namespace
    # would leave caching on and shared across users.
    client = llm_client._default_client_factory(
        api_key="pk-test",
        base_url="https://example.invalid/v1",
        config={"cache": {"mode": "simple"}},
        cache_namespace="solace:user:u1",
    )
    try:
        namespace, config = _portkey_headers(client)
        assert namespace == "solace:user:u1"
        assert config == {"cache": {"mode": "simple"}}
    finally:
        await client.close()


async def test_mvp_056_default_factory_base_client_uncached_and_user_clients_namespaced():
    settings = LLMClientSettings(
        _env_file=None, portkey_api_key=SecretStr("pk-test"), enable_caching=True, cache_mode="simple"
    )
    client = UnifiedLLMClient(settings)
    await client.initialize()
    try:
        base_namespace, base_config = _portkey_headers(client._client)
        assert base_namespace is None
        assert "cache" not in base_config
        for user_id in ("user-a", "user-b"):
            namespace, config = _portkey_headers(client._client_for({"user_id": user_id}))
            assert namespace == f"solace:user:{user_id}"
            assert config["cache"] == {"mode": "simple"}
    finally:
        await client.shutdown()


def test_mvp_056_validator_error_never_echoes_settings_input(monkeypatch):
    monkeypatch.setenv("LLM_PORTKEY_API_KEY", "pk-synthetic-leak-probe")
    monkeypatch.setenv("LLM_ANTHROPIC_API_KEY", "sk-synthetic-leak-probe")
    with pytest.raises(ValueError, match="semantic") as exc:
        LLMClientSettings(_env_file=None, enable_caching=True, cache_mode="semantic")
    message = str(exc.value)
    assert "input_value" not in message
    assert "leak-probe" not in message and "pk-syn" not in message and "sk-syn" not in message
