"""WS-09.F6 (AUD-WS-09-1..3): LLM client behaviour that no test held."""
from __future__ import annotations

import botocore.session
import pytest
import structlog
from botocore import UNSIGNED
from botocore.config import Config
from botocore.stub import Stubber
from pydantic import SecretStr

from services.shared.infrastructure.llm_client import (
    BedrockSettings,
    LLMClientSettings,
    LLMConfigurationError,
    LLMUnavailableError,
    UnifiedLLMClient,
)

MODEL_ID = "test.synthetic-model-v1"  # synthetic; never a real AWS model id
MARKER = "SYNTHETIC-MARKER-7f3a"


@pytest.fixture(autouse=True)
def _isolated(monkeypatch):
    for name in ("BEDROCK_SEND_TEMPERATURE", "BEDROCK_EFFORT", "BEDROCK_REASONING_TOKENS", "BEDROCK_ENDPOINT_URL",
                 "BEDROCK_TIMEOUT_SECONDS", "BEDROCK_MODEL_ID", "LLM_PROVIDER", "LLM_ENABLE_CACHING",
                 "LLM_PHI_EGRESS_APPROVED"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("ENVIRONMENT", "test")


def _broken_factory(**_):
    raise RuntimeError(f"bad region or SDK setting {MARKER}")


def _broken_client(route: str, env: str) -> UnifiedLLMClient:
    if route == "portkey":
        return UnifiedLLMClient(LLMClientSettings(_env_file=None, portkey_api_key=SecretStr("pk-test")),
                                client_factory=_broken_factory)
    return UnifiedLLMClient(
        LLMClientSettings(_env_file=None, provider="bedrock", phi_egress_approved=env == "production"),
        bedrock_settings=BedrockSettings(model_id=MODEL_ID), bedrock_client_factory=_broken_factory)


@pytest.mark.parametrize("route", ["portkey", "bedrock"])
async def test_ws09_f6_a_factory_that_fails_disables_the_llm_outside_strict(route):
    """MVP-199: a bad SDK or region setting must not stop a dev or test service from starting."""
    client = _broken_client(route, "test")
    with structlog.testing.capture_logs() as logs:
        await client.initialize()
    assert client.is_initialized and not client.is_available
    assert await client.readiness() == (False, "disabled: client initialization failed")
    [line] = [log for log in logs if log["event"] == "unified_llm_client_initialization_failed"]
    assert line["error_type"] == "RuntimeError"
    assert MARKER not in repr(logs)


async def test_ws09_f6_a_factory_that_fails_stops_a_strict_start_with_the_type_alone(monkeypatch):
    monkeypatch.setenv("ENVIRONMENT", "production")
    client = _broken_client("bedrock", "production")
    with structlog.testing.capture_logs() as logs, pytest.raises(LLMConfigurationError) as refused:
        await client.initialize()
    assert str(refused.value) == "LLM client initialization failed: RuntimeError"
    assert not client.is_initialized and not client.is_available
    assert [log["event"] for log in logs] == ["unified_llm_client_initialization_failed"]
    assert MARKER not in repr(logs)


def _stubbed():
    runtime = botocore.session.get_session().create_client(
        "bedrock-runtime", region_name="us-east-1", config=Config(signature_version=UNSIGNED))
    return runtime, Stubber(runtime)


async def _bedrock(runtime, **bedrock) -> UnifiedLLMClient:
    client = UnifiedLLMClient(LLMClientSettings(_env_file=None, provider="bedrock"),
                              bedrock_settings=BedrockSettings(model_id=MODEL_ID, **bedrock),
                              bedrock_client_factory=lambda **_: runtime)
    await client.initialize()
    return client


@pytest.mark.parametrize("code", [f"the prompt was {MARKER}", "x" * 65], ids=["sentence", "too-long"])
async def test_ws09_f6_an_error_code_that_is_no_code_is_logged_as_unrecognized(code):
    """error_code is a safe key of the log filter, so this check is all that keeps an echoed prompt out of a line."""
    runtime, stubber = _stubbed()
    stubber.add_client_error("converse", service_error_code=code, service_message="m", http_status_code=400)
    client = await _bedrock(runtime)
    with structlog.testing.capture_logs() as logs, stubber, pytest.raises(LLMUnavailableError):
        await client.generate(system_prompt="s", user_message="u", service_name="t")
    [line] = [log for log in logs if log["event"] == "llm_generation_failed"]
    assert line["error_code"] == "unrecognized"
    assert code not in repr(logs) and MARKER not in repr(logs)


async def test_ws09_f6_blank_texts_are_dropped_and_a_temperature_of_zero_is_sent():
    """Bedrock refuses the whole turn for one blank block; the 'structured' preset is 0.0, which is falsy."""
    runtime, stubber = _stubbed()
    stubber.add_response("converse", {
        "output": {"message": {"role": "assistant", "content": [{"text": "Synthetic reply."}]}},
        "stopReason": "end_turn", "usage": {"inputTokens": 1, "outputTokens": 1, "totalTokens": 2},
        "metrics": {"latencyMs": 1},
    }, {
        "modelId": MODEL_ID,
        "system": [{"text": "SYS"}],
        "messages": [{"role": "user", "content": [{"text": "a"}, {"text": "now"}]}],
        "inferenceConfig": {"maxTokens": 100, "temperature": 0.0},
    })
    client = await _bedrock(runtime, send_temperature=True, reasoning_tokens=0)
    with stubber:
        assert await client.generate(
            system_prompt="SYS", user_message="now", service_name="t", max_tokens=100, task_type="structured",
            conversation_history=[{"role": "user", "content": "a"}, {"role": "assistant", "content": " \n\t "},
                                  {"role": "system", "content": "   "}],
        ) == "Synthetic reply."
        stubber.assert_no_pending_responses()


class _Slow:
    def converse(self, **_):
        raise TimeoutError


class _Empty:
    def converse(self, **_):
        return {"output": {"message": {"role": "assistant", "content": []}}, "stopReason": "end_turn"}


@pytest.mark.parametrize("runtime,reason", [(_Slow(), "timeout"), (_Empty(), "empty_response")],
                         ids=["timeout", "empty-reply"])
async def test_ws09_f6_a_turn_without_a_reply_counts_as_an_error(runtime, reason):
    client = await _bedrock(runtime)
    with pytest.raises(LLMUnavailableError) as failed:
        await client.generate(system_prompt="s", user_message="u", service_name="t")
    assert failed.value.reason == reason
    statistics = client.get_statistics()
    assert (statistics["total_requests"], statistics["total_errors"]) == (1, 1)
