"""WS-09.F7: the request that every present Bedrock model takes, and replies that did not end by themselves."""
from __future__ import annotations

from types import SimpleNamespace

import pytest
import structlog
from botocore.exceptions import ClientError

from services.shared.infrastructure.llm_client import (
    BedrockSettings,
    LLMClientSettings,
    LLMUnavailableError,
    UnifiedLLMClient,
)

MODEL_ID = "test.synthetic-model-v1"  # synthetic; never a real AWS model id
CUT_TEXT = "SYNTHETIC-FRAGMENT that ends at"


@pytest.fixture(autouse=True)
def _isolated(monkeypatch):
    for name in ("BEDROCK_SEND_TEMPERATURE", "BEDROCK_EFFORT", "BEDROCK_REASONING_TOKENS", "BEDROCK_ENDPOINT_URL",
                 "BEDROCK_TIMEOUT_SECONDS", "LLM_PROVIDER", "LLM_ENABLE_CACHING"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("ENVIRONMENT", "test")


def _reply(text="Synthetic reply.", stop="end_turn", blocks=None):
    reply = {"output": {"message": {"role": "assistant", "content": blocks if blocks is not None else [{"text": text}]}},
             "usage": {"inputTokens": 1, "outputTokens": 1, "totalTokens": 2}, "metrics": {"latencyMs": 1}}
    return reply if stop is None else {**reply, "stopReason": stop}


def _refusal(message, code="ValidationException"):
    return ClientError({"Error": {"Code": code, "Message": message}}, "Converse")


class _Runtime:
    """The bedrock-runtime client: gives its answers in turn, the last one for ever."""

    def __init__(self, *answers):
        self.answers, self.requests = list(answers), []

    def converse(self, **request):
        self.requests.append(request)
        answer = self.answers.pop(0) if len(self.answers) > 1 else self.answers[0]
        if isinstance(answer, Exception):
            raise answer
        return answer


async def _client(runtime, **bedrock):
    client = UnifiedLLMClient(
        LLMClientSettings(_env_file=None, provider="bedrock"),
        bedrock_settings=BedrockSettings(model_id=MODEL_ID, **bedrock),
        bedrock_client_factory=lambda **_: runtime,
    )
    await client.initialize()
    return client


async def _ask(client, **kwargs):
    return await client.generate(system_prompt="s", user_message="u", service_name="t", **kwargs)


async def _failure(client, **kwargs):
    with pytest.raises(LLMUnavailableError) as failed:
        await _ask(client, **kwargs)
    return failed.value


# --- What is sent ----------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("kwargs", [{}, {"temperature": 0.3}, {"task_type": "structured"}, {"task_type": "crisis"}])
async def test_ws09_f7_by_default_no_sampling_setting_is_sent(kwargs):
    runtime = _Runtime(_reply())
    await _ask(await _client(runtime), max_tokens=100, **kwargs)
    [request] = runtime.requests
    # The reasoning of a model that thinks counts in maxTokens, so the answer keeps its own 100 beside it.
    assert request["inferenceConfig"] == {"maxTokens": 100 + BedrockSettings().reasoning_tokens}
    assert BedrockSettings().reasoning_tokens >= 1024
    assert set(request) == {"modelId", "system", "messages", "inferenceConfig"}


async def test_ws09_f7_the_configuration_says_what_the_model_takes(monkeypatch):
    monkeypatch.setenv("BEDROCK_SEND_TEMPERATURE", "true")
    monkeypatch.setenv("BEDROCK_EFFORT", "low")
    monkeypatch.setenv("BEDROCK_REASONING_TOKENS", "0")
    runtime = _Runtime(_reply())
    await _ask(await _client(runtime), max_tokens=100, task_type="crisis")
    [request] = runtime.requests
    assert request["inferenceConfig"] == {"maxTokens": 100, "temperature": 0.2}
    assert request["additionalModelRequestFields"] == {"output_config": {"effort": "low"}}


@pytest.mark.parametrize("setting", [{"effort": "lots"}, {"reasoning_tokens": -1}])
def test_ws09_f7_a_setting_that_no_model_can_take_stops_the_start(setting):
    with pytest.raises(ValueError):
        BedrockSettings(model_id=MODEL_ID, **setting)


# --- How a reply ended -----------------------------------------------------------------------------------------------

@pytest.mark.parametrize("stop", ["end_turn", "stop_sequence"])
async def test_ws09_f7_a_reply_that_ended_by_itself_is_an_answer(stop):
    assert await _ask(await _client(_Runtime(_reply(stop=stop)))) == "Synthetic reply."


@pytest.mark.parametrize(("stop", "reason"), [
    ("max_tokens", "truncated"), ("model_context_window_exceeded", "truncated"),
    ("content_filtered", "stopped"), ("guardrail_intervened", "stopped"), ("malformed_model_output", "stopped"),
    ("malformed_tool_use", "stopped"), ("tool_use", "stopped"), ("a_reason_of_next_year", "stopped"), (None, "stopped"),
])
async def test_ws09_f7_a_reply_that_did_not_end_by_itself_is_no_answer(stop, reason):
    client = await _client(_Runtime(_reply(CUT_TEXT, stop)))
    with structlog.testing.capture_logs() as logs:
        failed = await _failure(client)
    assert failed.reason == reason and client.get_statistics()["total_errors"] == 1
    # Only who looks for a risk that the reply has named may read it, and nobody prints it by accident.
    assert failed.partial_text == CUT_TEXT
    assert CUT_TEXT not in str(failed) + repr(failed) + repr(logs)
    [line] = [log for log in logs if log["event"] == "llm_generation_failed"]
    assert line["stopped_by"] == ({None: "missing", "a_reason_of_next_year": "unrecognized"}.get(stop, stop))


async def test_ws09_f7_reasoning_that_used_all_the_room_is_a_cut_reply():
    blocks = [{"reasoningContent": {"reasoningText": {"text": "SYNTHETIC-THOUGHT"}}}]
    failed = await _failure(await _client(_Runtime(_reply(stop="max_tokens", blocks=blocks))))
    assert (failed.reason, failed.partial_text) == ("truncated", "")


async def test_ws09_f7_a_cut_reply_is_asked_for_once_more_with_room():
    runtime = _Runtime(_reply(CUT_TEXT, "max_tokens"), _reply())
    client = await _client(runtime, reasoning_tokens=50)
    assert await _ask(client, max_tokens=100, repeat_if_cut=True) == "Synthetic reply."
    first, second = runtime.requests
    assert first["inferenceConfig"] == {"maxTokens": 150} and second["inferenceConfig"] == {"maxTokens": 300}
    assert first["messages"] == second["messages"] and first["system"] == second["system"]
    assert client.get_statistics()["total_errors"] == 0


async def test_ws09_f7_a_reply_that_is_cut_again_is_no_answer():
    runtime = _Runtime(_reply(CUT_TEXT, "max_tokens"))
    assert (await _failure(await _client(runtime), repeat_if_cut=True)).reason == "truncated"
    assert len(runtime.requests) == 2


@pytest.mark.parametrize("stop", ["model_context_window_exceeded", "content_filtered", "guardrail_intervened"])
async def test_ws09_f7_more_room_does_not_help_these(stop):
    runtime = _Runtime(_reply(CUT_TEXT, stop))
    await _failure(await _client(runtime), repeat_if_cut=True)
    assert len(runtime.requests) == 1


async def test_ws09_f7_a_caller_that_reads_json_is_never_kept_waiting_for_a_second_reply():
    runtime = _Runtime(_reply(CUT_TEXT, "max_tokens"), _reply())
    assert (await _failure(await _client(runtime))).reason == "truncated" and len(runtime.requests) == 1


@pytest.mark.parametrize(("finish", "reason"), [
    ("stop", None), ("length", "truncated"), ("content_filter", "stopped"), ("tool_calls", "stopped"), (None, "stopped")])
async def test_ws09_f7_the_development_route_reads_how_a_reply_ended_too(finish, reason):
    async def create(**_):
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=CUT_TEXT), finish_reason=finish)])

    gateway = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    client = UnifiedLLMClient(LLMClientSettings(_env_file=None, provider="portkey", portkey_api_key="synthetic"),
                              client_factory=lambda **_: gateway)
    await client.initialize()
    if reason is None:
        assert await _ask(client) == CUT_TEXT
    else:
        assert (await _failure(client)).reason == reason


# --- A setting that the model refuses --------------------------------------------------------------------------------

QUOTE = "SYNTHETIC-PROVIDER-WORDS"


@pytest.mark.parametrize(("sent", "message", "variable"), [
    ({"send_temperature": True}, f"`temperature` is deprecated for this model. {QUOTE}", "BEDROCK_SEND_TEMPERATURE"),
    ({"effort": "xhigh"}, f"output_config.effort: Extra inputs are not permitted {QUOTE}", "BEDROCK_EFFORT"),
    ({}, f"The maximum tokens you requested exceeds the model limit {QUOTE}", "BEDROCK_REASONING_TOKENS"),
])
async def test_ws09_f7_a_refused_setting_is_named_once_for_the_operator(sent, message, variable):
    runtime = _Runtime(_refusal(message))
    client = await _client(runtime, **sent)
    with structlog.testing.capture_logs() as logs:
        reasons = {(await _failure(client)).reason for _ in range(3)}
    assert reasons == {"setting_refused"}
    [told] = [log for log in logs if log["event"] == "llm_setting_refused_by_model"]
    assert told["variable"] == variable and told["log_level"] == "error" and variable in told["hint"]
    assert QUOTE not in repr(logs)
    ready, detail = await client.readiness()
    assert ready is False and variable in detail and QUOTE not in detail
    # The model takes the request again, for example after a change on the side of the provider.
    runtime.answers = [_reply()]
    await _ask(client)
    assert await client.readiness() == (True, "ok")


@pytest.mark.parametrize(("sent", "error"), [
    ({}, _refusal("`temperature` is deprecated for this model.")),   # it was not sent
    ({"send_temperature": True}, _refusal("The provided model identifier is invalid.")),
    ({"send_temperature": True}, _refusal("temperature", code="ThrottlingException")),
    ({}, _refusal("input length and `max_tokens` exceed context limit")),   # a long message, no setting
])
async def test_ws09_f7_every_other_refusal_stays_a_provider_error(sent, error):
    client = await _client(_Runtime(error), **sent)
    with structlog.testing.capture_logs() as logs:
        assert (await _failure(client)).reason == "provider_error"
    assert not [log for log in logs if log["event"] == "llm_setting_refused_by_model"]
    assert await client.readiness() == (True, "ok")
