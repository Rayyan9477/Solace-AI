"""MVP-057: the LLM client reads only the documented names and honours LLM_PHI_EGRESS_APPROVED (D-04: strict runs Bedrock)."""
from __future__ import annotations

import pytest

from services.shared.infrastructure.llm_client import (
    BedrockSettings,
    LLMClientSettings,
    LLMConfigurationError,
    UnifiedLLMClient,
)

_NAMES = (
    "LLM_PORTKEY_API_KEY", "LLM_ANTHROPIC_API_KEY", "LLM_OPENAI_API_KEY", "LLM_PHI_EGRESS_APPROVED",
    "LLM_ENABLE_FALLBACK", "LLM_PROVIDER", "PORTKEY_API_KEY", "ANTHROPIC_API_KEY", "OPENAI_API_KEY",
    "BEDROCK_MODEL_ID", "BEDROCK_ENDPOINT_URL",
)
MODEL_ID = "test.synthetic-model-v1"  # synthetic; never a real AWS model id


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch):
    for name in _NAMES:
        monkeypatch.delenv(name, raising=False)


def _factory(calls):
    def factory(**kwargs):
        calls.append(kwargs)
        return object()

    return factory


def _bedrock_client(calls, **bedrock):
    return UnifiedLLMClient(
        LLMClientSettings(_env_file=None),
        bedrock_settings=BedrockSettings(**bedrock),
        bedrock_client_factory=_factory(calls),
    )


async def test_mvp_057_undocumented_names_are_never_read(monkeypatch):
    monkeypatch.setenv("ENVIRONMENT", "test")
    monkeypatch.setenv("PORTKEY_API_KEY", "pk-unprefixed-value")  # the name STAGING-BRINGUP documents
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-unprefixed-value")  # the name .env.example documents
    calls = []
    client = UnifiedLLMClient(LLMClientSettings(_env_file=None), client_factory=_factory(calls))
    await client.initialize()
    assert client.is_available is False
    assert calls == []
    assert await client.readiness() == (False, "disabled: missing LLM_PORTKEY_API_KEY")


async def test_mvp_057_strict_approved_requires_bedrock_model_id(monkeypatch):
    monkeypatch.setenv("ENVIRONMENT", "production")
    monkeypatch.setenv("LLM_PROVIDER", "bedrock")
    monkeypatch.setenv("LLM_PHI_EGRESS_APPROVED", "true")
    monkeypatch.setenv("PORTKEY_API_KEY", "pk-unprefixed-value")
    calls = []
    client = _bedrock_client(calls)
    with pytest.raises(LLMConfigurationError) as exc:
        await client.initialize()
    assert "BEDROCK_MODEL_ID" in str(exc.value)
    assert "pk-unprefixed-value" not in str(exc.value)
    assert calls == []


@pytest.mark.parametrize("env", ["staging", "production"])
async def test_mvp_057_strict_not_approved_is_disabled_and_reported(monkeypatch, env):
    monkeypatch.setenv("ENVIRONMENT", env)
    monkeypatch.setenv("LLM_PROVIDER", "bedrock")
    calls = []
    client = _bedrock_client(calls, model_id=MODEL_ID)
    await client.initialize()
    assert client.is_available is False
    assert calls == []
    assert await client.readiness() == (False, "disabled: LLM_PHI_EGRESS_APPROVED is false")


async def test_mvp_057_strict_approved_bedrock_is_available(monkeypatch):
    monkeypatch.setenv("ENVIRONMENT", "staging")
    monkeypatch.setenv("LLM_PROVIDER", "bedrock")
    monkeypatch.setenv("LLM_PHI_EGRESS_APPROVED", "true")
    calls = []
    client = _bedrock_client(calls, model_id=MODEL_ID)
    await client.initialize()
    assert client.is_available is True
    assert len(calls) == 1
    assert await client.readiness() == (True, "ok")


async def test_mvp_057_bedrock_without_model_id_is_reported(monkeypatch):
    monkeypatch.setenv("ENVIRONMENT", "test")
    monkeypatch.setenv("LLM_PROVIDER", "bedrock")
    client = _bedrock_client([])
    await client.initialize()
    assert await client.readiness() == (False, "disabled: missing BEDROCK_MODEL_ID")


async def test_mvp_057_documented_names_reach_the_gateway(monkeypatch):
    monkeypatch.setenv("ENVIRONMENT", "test")
    monkeypatch.setenv("LLM_PORTKEY_API_KEY", "pk-test")
    monkeypatch.setenv("LLM_ANTHROPIC_API_KEY", "sk-test")
    calls = []
    client = UnifiedLLMClient(LLMClientSettings(_env_file=None), client_factory=_factory(calls))
    await client.initialize()
    assert client.is_available is True
    assert calls[0]["api_key"] == "pk-test"
    assert calls[0]["config"]["targets"][0]["api_key"] == "sk-test"
    assert await client.readiness() == (True, "ok")


def test_mvp_057_egress_flag_defaults_to_false():
    assert LLMClientSettings(_env_file=None).phi_egress_approved is False


async def test_mvp_057_generate_on_egress_disabled_client_raises_disabled(monkeypatch):
    from services.shared.infrastructure.llm_client import LLMUnavailableError

    monkeypatch.setenv("ENVIRONMENT", "staging")
    monkeypatch.setenv("LLM_PROVIDER", "bedrock")
    calls = []
    client = _bedrock_client(calls, model_id=MODEL_ID)
    await client.initialize()
    with pytest.raises(LLMUnavailableError) as exc:
        await client.generate(system_prompt="s", user_message="u", service_name="svc")
    assert exc.value.reason == "disabled"
    assert calls == []


async def test_mvp_057_factory_import_failure_reports_library_not_variable(monkeypatch):
    monkeypatch.setenv("ENVIRONMENT", "test")
    monkeypatch.setenv("LLM_PROVIDER", "bedrock")

    def factory(**kwargs):
        raise ImportError("boto3")

    client = UnifiedLLMClient(
        LLMClientSettings(_env_file=None),
        bedrock_settings=BedrockSettings(model_id=MODEL_ID),
        bedrock_client_factory=factory,
    )
    await client.initialize()
    assert await client.readiness() == (False, "disabled: client library unavailable")


async def test_mvp_057_never_initialized_reports_not_initialized():
    client = _bedrock_client([], model_id=MODEL_ID)
    assert await client.readiness() == (False, "disabled: not initialized")


# PR #8 review: strictness is the service's own environment OR the bare ENVIRONMENT (CLAUDE.md, IF-01). A service
# that is strict only through its own environment must hit the same D-04 gates.
@pytest.mark.parametrize("env", ["staging", "production"])
async def test_mvp_057_service_environment_alone_makes_the_client_strict(monkeypatch, env):
    monkeypatch.setenv("ENVIRONMENT", "development")
    monkeypatch.setenv("LLM_PROVIDER", "portkey")
    calls = []
    client = UnifiedLLMClient(LLMClientSettings(_env_file=None, service_environment=env),
                              client_factory=_factory(calls))
    with pytest.raises(LLMConfigurationError) as exc:
        await client.initialize()
    assert "LLM_PROVIDER must be bedrock" in str(exc.value)
    assert calls == []


async def test_mvp_057_service_environment_alone_refuses_caching(monkeypatch):
    monkeypatch.setenv("ENVIRONMENT", "development")
    with pytest.raises(ValueError, match="LLM_ENABLE_CACHING must be false in strict environments"):
        LLMClientSettings(_env_file=None, service_environment="production", enable_caching=True)


async def test_mvp_057_a_non_strict_service_environment_keeps_dev_behaviour(monkeypatch):
    monkeypatch.setenv("ENVIRONMENT", "development")
    calls = []
    client = UnifiedLLMClient(LLMClientSettings(_env_file=None, service_environment="development"),
                              client_factory=_factory(calls))
    await client.initialize()
    assert client.is_available is False  # no Portkey key: disabled outside strict, never raises