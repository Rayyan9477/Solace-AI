"""MVP-139: generate() raises LLMUnavailableError; generate_with_fallback returns LLMResult."""
from __future__ import annotations

import asyncio
from types import SimpleNamespace

import pytest
from pydantic import SecretStr

from services.shared.infrastructure.llm_client import LLMClientSettings, UnifiedLLMClient


@pytest.fixture(autouse=True)
def _env(monkeypatch):
    monkeypatch.setenv("ENVIRONMENT", "test")


def _client(create=None, *, key="pk-test", timeout=1):
    fake = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    settings = LLMClientSettings(_env_file=None, portkey_api_key=SecretStr(key), timeout_seconds=timeout)
    return UnifiedLLMClient(settings, client_factory=lambda **_: fake)


def _reply(text):
    return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=text), finish_reason="stop")])


async def test_mvp_139_unavailable_client_never_returns_a_sentinel():
    client = _client(key="")
    await client.initialize()
    with pytest.raises(Exception) as exc:
        await client.generate(system_prompt="s", user_message="hello", service_name="t")
    assert type(exc.value).__name__ == "LLMUnavailableError"
    assert exc.value.reason == "not_configured"


async def test_mvp_139_provider_error_raises_without_echoing_text():
    from services.shared.infrastructure.llm_client import LLMUnavailableError

    async def boom(**_):
        raise RuntimeError("upstream 500: prompt was 'hello there'")

    client = _client(boom)
    await client.initialize()
    with pytest.raises(LLMUnavailableError) as exc:
        await client.generate(system_prompt="s", user_message="hello there", service_name="t")
    assert exc.value.reason == "provider_error"
    assert "hello" not in str(exc.value)
    assert client.get_statistics()["total_errors"] == 1


async def test_mvp_139_timeout_raises_with_reason_timeout():
    from services.shared.infrastructure.llm_client import LLMUnavailableError

    async def hang(**_):
        await asyncio.sleep(30)

    client = _client(hang)
    await client.initialize()
    with pytest.raises(LLMUnavailableError) as exc:
        await client.generate(system_prompt="s", user_message="u", service_name="t")
    assert exc.value.reason == "timeout"


async def test_mvp_139_empty_completion_raises():
    from services.shared.infrastructure.llm_client import LLMUnavailableError

    async def empty(**_):
        return SimpleNamespace(choices=[])

    client = _client(empty)
    await client.initialize()
    with pytest.raises(LLMUnavailableError) as exc:
        await client.generate(system_prompt="s", user_message="u", service_name="t")
    assert exc.value.reason == "empty_response"


async def test_mvp_139_fallback_returns_degraded_llmresult():
    from services.shared.infrastructure.llm_client import LLMResult

    client = _client(key="")
    await client.initialize()
    result = await client.generate_with_fallback(
        system_prompt="s", user_message="u", fallback_response="template reply", service_name="t"
    )
    assert result == LLMResult(text="template reply", degraded=True, provider="fallback")


async def test_mvp_139_fallback_success_is_not_degraded():
    from services.shared.infrastructure.llm_client import LLMResult

    async def ok(**_):
        return _reply("real reply")

    client = _client(ok)
    await client.initialize()
    result = await client.generate_with_fallback(
        system_prompt="s", user_message="u", fallback_response="template", service_name="t"
    )
    assert result == LLMResult(text="real reply", degraded=False, provider="anthropic")
