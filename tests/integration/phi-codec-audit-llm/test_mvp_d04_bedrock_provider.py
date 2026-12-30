"""D-04 (2026-10-19): the Bedrock Converse provider is the only real-user LLM route in strict environments."""
from __future__ import annotations

import asyncio
import sys
import threading
from concurrent.futures import ThreadPoolExecutor

import botocore.session
import pytest
from botocore import UNSIGNED
from botocore.config import Config
from botocore.exceptions import ReadTimeoutError
from botocore.stub import Stubber

from services.shared.infrastructure import llm_client as llm_module
from services.shared.infrastructure.llm_client import (
    BedrockSettings,
    LLMClientSettings,
    LLMConfigurationError,
    LLMResult,
    LLMUnavailableError,
    UnifiedLLMClient,
)

MODEL_ID = "test.synthetic-model-v1"  # synthetic; never a real AWS model id
REPLY = {
    "output": {"message": {"role": "assistant", "content": [{"text": "Synthetic reply."}]}},
    "stopReason": "end_turn",
    "usage": {"inputTokens": 12, "outputTokens": 3, "totalTokens": 15},
    "metrics": {"latencyMs": 42},
}
HISTORY = [
    {"role": "system", "content": "[User Context] memories"},
    {"role": "assistant", "content": "Welcome back."},
    {"role": "user", "content": "a"},
    {"role": "assistant", "content": "ok"},
    {"role": "user", "content": "b"},
]


@pytest.fixture(autouse=True)
def _isolated(monkeypatch, tmp_path):
    for name in (
        "AWS_PROFILE", "AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY", "AWS_SESSION_TOKEN",
        "LLM_PROVIDER", "LLM_PHI_EGRESS_APPROVED", "LLM_ENABLE_CACHING",
        "BEDROCK_REGION", "BEDROCK_MODEL_ID", "BEDROCK_ENDPOINT_URL", "BEDROCK_TIMEOUT_SECONDS",
        "BEDROCK_SEND_TEMPERATURE", "BEDROCK_EFFORT", "BEDROCK_REASONING_TOKENS",
        "AWS_ENDPOINT_URL", "AWS_ENDPOINT_URL_BEDROCK_RUNTIME", "AWS_IGNORE_CONFIGURED_ENDPOINT_URLS",
    ):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("AWS_CONFIG_FILE", str(tmp_path / "no-config"))
    monkeypatch.setenv("AWS_SHARED_CREDENTIALS_FILE", str(tmp_path / "no-credentials"))
    monkeypatch.setenv("AWS_EC2_METADATA_DISABLED", "true")
    monkeypatch.setenv("ENVIRONMENT", "test")


def _stubbed():
    runtime = botocore.session.get_session().create_client(
        "bedrock-runtime", region_name="us-east-1", config=Config(signature_version=UNSIGNED)
    )
    return runtime, Stubber(runtime)


def _client(runtime=None, calls=None, **bedrock):
    def factory(**kwargs):
        if calls is not None:
            calls.append(kwargs)
        return runtime if runtime is not None else object()

    return UnifiedLLMClient(
        LLMClientSettings(_env_file=None, provider="bedrock"),
        bedrock_settings=BedrockSettings(**{"model_id": MODEL_ID, **bedrock}),
        bedrock_client_factory=factory,
    )


class _RecordingLogger:
    def __init__(self):
        self.events = []

    def _record(self, event, **kwargs):
        self.events.append((event, kwargs))

    debug = info = warning = error = exception = _record


class _HangingRuntime:
    def __init__(self):
        self.release = threading.Event()

    def converse(self, **_):
        self.release.wait(5)
        return REPLY


class _TimeoutRuntime:
    def converse(self, **_):
        raise ReadTimeoutError(endpoint_url="http://fake-llm.invalid")


async def test_d04_converse_request_shape_and_reply():
    runtime, stubber = _stubbed()
    stubber.add_response("converse", REPLY, {
        "modelId": MODEL_ID,
        "system": [{"text": "SYS"}, {"text": "[User Context] memories"}],
        "messages": [
            {"role": "user", "content": [{"text": "a"}]},
            {"role": "assistant", "content": [{"text": "ok"}]},
            {"role": "user", "content": [{"text": "b"}, {"text": "now"}]},
        ],
        "inferenceConfig": {"maxTokens": 1024, "temperature": 0.2},
    })
    client = _client(runtime, send_temperature=True, reasoning_tokens=0)
    await client.initialize()
    with stubber:
        result = await client.generate_with_fallback(
            system_prompt="SYS", user_message="now", fallback_response="template",
            conversation_history=HISTORY, task_type="crisis", service_name="t",
            metadata={"user_id": "user-a", "request_id": "r1"},
        )
        stubber.assert_no_pending_responses()
    assert result == LLMResult(text="Synthetic reply.", degraded=False, provider="bedrock")


async def test_d04_identical_prompts_are_never_served_from_a_cache():
    runtime, stubber = _stubbed()
    expected = {
        "modelId": MODEL_ID,
        "system": [{"text": "s"}],
        "messages": [{"role": "user", "content": [{"text": "same"}]}],
        "inferenceConfig": {"maxTokens": 1024, "temperature": 0.7},
    }
    stubber.add_response("converse", REPLY, expected)
    stubber.add_response("converse", REPLY, expected)
    client = _client(runtime, send_temperature=True, reasoning_tokens=0)
    await client.initialize()
    with stubber:
        for _ in range(2):
            assert await client.generate(system_prompt="s", user_message="same", service_name="t") == "Synthetic reply."
        stubber.assert_no_pending_responses()


async def test_d04_client_error_is_provider_error_without_prompt_text(monkeypatch):
    recorder = _RecordingLogger()
    monkeypatch.setattr(llm_module, "logger", recorder)
    runtime, stubber = _stubbed()
    stubber.add_client_error(
        "converse", service_error_code="ThrottlingException",
        service_message="Too many requests for: hello there", http_status_code=429,
    )
    client = _client(runtime)
    await client.initialize()
    with stubber, pytest.raises(LLMUnavailableError) as exc:
        await client.generate(system_prompt="s", user_message="hello there", service_name="t")
    assert exc.value.reason == "provider_error"
    assert "hello" not in str(exc.value)
    assert exc.value.__cause__ is None and exc.value.__suppress_context__ is True
    assert client.get_statistics()["total_errors"] == 1
    failed = [kwargs for event, kwargs in recorder.events if event == "llm_generation_failed"]
    assert failed and failed[0]["error_code"] == "ThrottlingException"
    assert "hello there" not in repr(recorder.events)


async def test_d04_slow_call_times_out_off_the_event_loop():
    runtime = _HangingRuntime()
    client = _client(runtime, timeout_seconds=0.2)
    await client.initialize()
    try:
        with pytest.raises(LLMUnavailableError) as exc:
            await client.generate(system_prompt="s", user_message="u", service_name="t")
    finally:
        runtime.release.set()
    assert exc.value.reason == "timeout"


async def test_d04_botocore_read_timeout_maps_to_timeout():
    client = _client(_TimeoutRuntime())
    await client.initialize()
    with pytest.raises(LLMUnavailableError) as exc:
        await client.generate(system_prompt="s", user_message="u", service_name="t")
    assert exc.value.reason == "timeout"


async def test_d04_reply_without_text_is_empty_response():
    runtime, stubber = _stubbed()
    stubber.add_response("converse", {**REPLY, "output": {"message": {"role": "assistant", "content": []}}})
    client = _client(runtime)
    await client.initialize()
    with stubber, pytest.raises(LLMUnavailableError) as exc:
        await client.generate(system_prompt="s", user_message="u", service_name="t")
    assert exc.value.reason == "empty_response"


async def test_d04_client_config_has_timeouts_bounded_retries_and_no_credentials():
    calls = []
    client = _client(calls=calls)
    await client.initialize()
    assert client.is_available is True
    assert set(calls[0]) == {"region_name", "endpoint_url", "config"}
    assert calls[0]["region_name"] == "us-east-1"
    assert calls[0]["endpoint_url"] is None
    config = calls[0]["config"]
    assert (config.connect_timeout, config.read_timeout) == (5, 20.0)
    assert config.retries == {"total_max_attempts": 2, "mode": "standard"}
    assert config.signature_version is not UNSIGNED


async def test_d04_test_endpoint_is_unsigned():
    calls = []
    client = _client(calls=calls, endpoint_url="http://fake-llm:8080")
    await client.initialize()
    assert calls[0]["endpoint_url"] == "http://fake-llm:8080"
    assert calls[0]["config"].signature_version is UNSIGNED


@pytest.mark.parametrize("env", ["staging", "production"])
async def test_d04_strict_refuses_portkey(monkeypatch, env):
    monkeypatch.setenv("ENVIRONMENT", env)
    calls = []
    client = UnifiedLLMClient(
        LLMClientSettings(_env_file=None, provider="portkey"), client_factory=lambda **kw: calls.append(kw)
    )
    with pytest.raises(LLMConfigurationError, match="LLM_PROVIDER"):
        await client.initialize()
    assert calls == []


@pytest.mark.parametrize("env", ["staging", "production"])
async def test_d04_strict_refuses_endpoint_override(monkeypatch, env):
    monkeypatch.setenv("ENVIRONMENT", env)
    calls = []
    client = _client(calls=calls, endpoint_url="http://fake-llm:8080")
    with pytest.raises(LLMConfigurationError) as exc:
        await client.initialize()
    assert "BEDROCK_ENDPOINT_URL" in str(exc.value)
    assert "fake-llm" not in str(exc.value)
    assert calls == []


@pytest.mark.parametrize("env", ["test", "staging"])
async def test_d04_missing_model_id_builds_no_client(monkeypatch, env):
    monkeypatch.setenv("ENVIRONMENT", env)
    calls = []
    client = _client(calls=calls, model_id="")
    await client.initialize()
    assert client.is_available is False
    assert calls == []


@pytest.mark.parametrize(("env", "raises"), [("test", False), ("production", True)])
async def test_d04_missing_boto3(monkeypatch, env, raises):
    monkeypatch.setenv("ENVIRONMENT", env)
    monkeypatch.setenv("LLM_PHI_EGRESS_APPROVED", "true")  # read from WS-09.4 on; strict approval is what reaches the SDK
    monkeypatch.setitem(sys.modules, "boto3", None)  # the lazy import raises ImportError
    client = UnifiedLLMClient(
        LLMClientSettings(_env_file=None, provider="bedrock"), bedrock_settings=BedrockSettings(model_id=MODEL_ID)
    )
    if raises:
        with pytest.raises(LLMConfigurationError):
            await client.initialize()
    else:
        await client.initialize()
        assert client.is_available is False


class _ClosableRuntime:
    def __init__(self):
        self.closed = False

    def close(self):  # botocore's BaseClient.close() is synchronous
        self.closed = True


async def test_d04_shutdown_closes_the_bedrock_client():
    runtime = _ClosableRuntime()
    client = _client(runtime)
    await client.initialize()
    assert client.is_available is True
    await client.shutdown()
    assert runtime.closed is True
    assert client.is_available is False


def test_d04_settings_defaults_and_provider_values():
    bedrock = BedrockSettings()
    assert (bedrock.region, bedrock.model_id, bedrock.endpoint_url, bedrock.timeout_seconds) == ("us-east-1", "", "", 20.0)
    assert LLMClientSettings(_env_file=None).provider == "portkey"
    with pytest.raises(ValueError):
        LLMClientSettings(_env_file=None, provider="openai")


# Fix round 1, W0918-SEC-1: only BEDROCK_ENDPOINT_URL (refused in strict) may move the endpoint.
AWS_BEDROCK_ENDPOINT = "https://bedrock-runtime.us-east-1.amazonaws.com"
REDIRECT = "http://redirect.invalid:9999"  # synthetic, unresolvable host


def _default_factory_client(built, **bedrock):
    def factory(**kwargs):
        built.append(llm_module._default_bedrock_client_factory(**kwargs))
        return built[-1]

    return UnifiedLLMClient(
        LLMClientSettings(_env_file=None, provider="bedrock"),
        bedrock_settings=BedrockSettings(**{"model_id": MODEL_ID, **bedrock}),
        bedrock_client_factory=factory,
    )


@pytest.mark.parametrize(
    "vector", ["AWS_ENDPOINT_URL_BEDROCK_RUNTIME", "AWS_ENDPOINT_URL", "profile_endpoint_url", "services_section"]
)
async def test_d04_configured_endpoint_urls_cannot_redirect_bedrock(monkeypatch, tmp_path, vector):
    monkeypatch.setenv("ENVIRONMENT", "production")
    monkeypatch.setenv("LLM_PHI_EGRESS_APPROVED", "true")  # WS-09.4: strict builds a client only once approved
    monkeypatch.setenv("AWS_IGNORE_CONFIGURED_ENDPOINT_URLS", "false")
    shared_config = tmp_path / "shared-config"
    if vector == "profile_endpoint_url":
        shared_config.write_text(f"[default]\nendpoint_url = {REDIRECT}\n")
    elif vector == "services_section":
        shared_config.write_text(
            f"[default]\nservices = redirect\n\n[services redirect]\nbedrock_runtime =\n  endpoint_url = {REDIRECT}\n"
        )
    else:
        monkeypatch.setenv(vector, REDIRECT)
    if shared_config.exists():
        monkeypatch.setenv("AWS_CONFIG_FILE", str(shared_config))
    built = []
    client = _default_factory_client(built)
    await client.initialize()
    try:
        assert client.is_available is True
        assert built[0].meta.endpoint_url == AWS_BEDROCK_ENDPOINT
    finally:
        await client.shutdown()


async def test_d04_test_endpoint_still_wins_over_configured_endpoint_urls(monkeypatch):
    monkeypatch.setenv("AWS_ENDPOINT_URL", REDIRECT)
    monkeypatch.setenv("AWS_ENDPOINT_URL_BEDROCK_RUNTIME", REDIRECT)
    built = []
    client = _default_factory_client(built, endpoint_url="http://fake-llm:8080")
    await client.initialize()
    try:
        assert built[0].meta.endpoint_url == "http://fake-llm:8080"
    finally:
        await client.shutdown()


async def test_d04_client_config_ignores_configured_endpoint_urls():
    calls = []
    client = _client(calls=calls)
    await client.initialize()
    assert calls[0]["config"].ignore_configured_endpoint_urls is True


# Fix round 1, W0918-SEC-2: Converse runs on a small pool owned by the client, never on the
# event loop's default executor (loop.getaddrinfo and the rest of the process use that one).
class _RecordingHangingRuntime:
    def __init__(self):
        self.release = threading.Event()
        self.threads = []

    def converse(self, **_):
        self.threads.append(threading.current_thread())
        self.release.wait(5)
        return REPLY


async def _wait_until_exited(thread, seconds=2.0):
    for _ in range(int(seconds / 0.05)):
        if not thread.is_alive():
            return
        await asyncio.sleep(0.05)


async def test_d04_stalled_bedrock_call_does_not_hold_the_default_executor():
    loop = asyncio.get_running_loop()
    loop.set_default_executor(ThreadPoolExecutor(max_workers=1))
    runtime = _RecordingHangingRuntime()
    client = _client(runtime, timeout_seconds=0.2)
    await client.initialize()
    try:
        with pytest.raises(LLMUnavailableError) as exc:
            await client.generate(system_prompt="s", user_message="u", service_name="t")
        assert exc.value.reason == "timeout"
        # The Bedrock thread is still stalled; default-executor work (getaddrinfo) must still run.
        assert await asyncio.wait_for(loop.run_in_executor(None, lambda: "ok"), timeout=1.0) == "ok"
    finally:
        runtime.release.set()
        await client.shutdown()


async def test_d04_bedrock_pool_is_bounded_and_drops_calls_that_timed_out_queued(monkeypatch):
    monkeypatch.setattr(llm_module, "_BEDROCK_MAX_WORKERS", 1, raising=False)
    runtime = _RecordingHangingRuntime()
    client = _client(runtime, timeout_seconds=0.2)
    await client.initialize()
    try:
        results = await asyncio.gather(
            *(client.generate(system_prompt="s", user_message="u", service_name="t") for _ in range(2)),
            return_exceptions=True,
        )
        assert [getattr(r, "reason", r) for r in results] == ["timeout", "timeout"]
    finally:
        runtime.release.set()
        await client.shutdown()
    await _wait_until_exited(runtime.threads[0])
    # The queued call timed out before a worker was free: its prompt never reached Bedrock.
    assert len(runtime.threads) == 1


async def test_d04_shutdown_releases_the_bedrock_threads_without_waiting():
    runtime = _RecordingHangingRuntime()
    client = _client(runtime, timeout_seconds=0.2)
    await client.initialize()
    try:
        with pytest.raises(LLMUnavailableError):
            await client.generate(system_prompt="s", user_message="u", service_name="t")
        await asyncio.wait_for(client.shutdown(), timeout=1.0)  # never waits for the stalled call
    finally:
        runtime.release.set()
    (worker,) = runtime.threads
    await _wait_until_exited(worker)
    assert not worker.is_alive()
