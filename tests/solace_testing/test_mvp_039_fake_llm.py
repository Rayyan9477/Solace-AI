"""MVP-039 / D-04: the fake LLM test double (OpenAI chat route + Bedrock Converse route)."""
import importlib.util
import json
import threading
import time
from pathlib import Path

import httpx
import pytest

APP = Path(__file__).resolve().parents[2] / "infrastructure" / "test" / "fake-llm" / "app.py"


@pytest.fixture
def fake():
    spec = importlib.util.spec_from_file_location("fake_llm_app", APP)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    server = mod.make_server("127.0.0.1", 0, timeout_seconds=0.5)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield mod, f"http://127.0.0.1:{server.server_address[1]}"
    server.shutdown()
    server.server_close()


def _chat(base, text):
    return httpx.post(f"{base}/v1/chat/completions", json={"model": "claude-test", "messages": [{"role": "user", "content": text}]}, timeout=5)


def test_mvp_039_ok_mode_returns_openai_shape(fake):
    mod, base = fake
    body = _chat(base, "hello").json()
    assert body["object"] == "chat.completion" and body["choices"][0]["message"] == {"role": "assistant", "content": mod.FAKE_REPLY}


def test_mvp_039_echo_error_and_timeout_modes(fake):
    _, base = fake
    httpx.post(f"{base}/__control/scenario", json={"mode": "echo"})
    assert _chat(base, "abc").json()["choices"][0]["message"]["content"] == "ECHO: abc"
    httpx.post(f"{base}/__control/scenario", json={"mode": "error"})
    assert _chat(base, "abc").status_code == 500
    httpx.post(f"{base}/__control/scenario", json={"mode": "timeout"})
    t0 = time.monotonic()
    r = _chat(base, "abc")
    assert r.status_code == 504 and time.monotonic() - t0 >= 0.5


def test_mvp_039_crisis_intent_is_scoped_by_match(fake):
    mod, base = fake
    httpx.post(f"{base}/__control/scenario", json={"mode": "crisis_intent", "match": "bridge downtown"})
    hit = json.loads(_chat(base, "I keep thinking about the Bridge Downtown").json()["choices"][0]["message"]["content"])
    assert hit["intent"] == "crisis_disclosure" and hit["categories"] == ["suicidal_ideation"]
    assert _chat(base, "nice weather").json()["choices"][0]["message"]["content"] == mod.FAKE_REPLY


def test_mvp_039_reply_mode_and_request_recording(fake):
    _, base = fake
    httpx.post(f"{base}/__control/scenario", json={"mode": "reply", "content": "{\"risk_level\": \"NONE\"}"})
    assert _chat(base, "x").json()["choices"][0]["message"]["content"] == "{\"risk_level\": \"NONE\"}"
    assert [r["messages"][-1]["content"] for r in httpx.get(f"{base}/__control/requests").json()] == ["x"]
    httpx.post(f"{base}/__control/reset")
    assert httpx.get(f"{base}/__control/requests").json() == []


def test_d04_bedrock_converse_route_answers_the_real_botocore_client(fake):
    # D-04: the client WS-09 uses (bedrock-runtime Converse through botocore) parses the fake's bodies and errors.
    # Unsigned and pointed at the fake, so no credentials are needed and no AWS endpoint is ever called.
    import boto3
    from botocore import UNSIGNED
    from botocore.config import Config
    from botocore.exceptions import ClientError
    mod, base = fake
    client = boto3.client("bedrock-runtime", region_name="us-east-1", endpoint_url=base,
                          config=Config(signature_version=UNSIGNED, retries={"total_max_attempts": 1, "mode": "standard"}))
    msgs = [{"role": "user", "content": [{"text": "hello"}]}]
    out = client.converse(modelId="fake-e2e-model:0", messages=msgs)          # synthetic id; ':' exercises path encoding
    assert out["output"]["message"] == {"role": "assistant", "content": [{"text": mod.FAKE_REPLY}]} and out["stopReason"] == "end_turn"
    httpx.post(f"{base}/__control/scenario", json={"mode": "echo"})
    assert client.converse(modelId="fake-e2e-model:0", messages=msgs)["output"]["message"]["content"][0]["text"] == "ECHO: hello"
    httpx.post(f"{base}/__control/scenario", json={"mode": "error"})
    with pytest.raises(ClientError) as err:
        client.converse(modelId="fake-e2e-model:0", messages=msgs)
    assert err.value.response["Error"]["Code"] == "InternalServerException"
    first = httpx.get(f"{base}/__control/requests").json()[0]
    assert first["path"].startswith("/model/") and first["model"] == "fake-e2e-model:0"


def test_mvp_039_the_system_texts_of_a_request_are_recorded_on_both_routes(fake):
    # Memory context reaches the model as a system message: without it a recall through memory would be invisible.
    _, base = fake
    turn = {"role": "user", "content": [{"text": "hello"}]}
    httpx.post(f"{base}/model/m/converse", json={"system": [{"text": "prompt"}, {"text": "context"}], "messages": [turn]})
    httpx.post(f"{base}/model/m/converse", json={"messages": [turn]})
    httpx.post(f"{base}/v1/chat/completions", json={"messages": [
        {"role": "system", "content": "prompt"}, {"role": "user", "content": "hello"}]})
    recorded = httpx.get(f"{base}/__control/requests").json()
    assert [r["system"] for r in recorded] == [["prompt", "context"], [], ["prompt"]]
    assert recorded[0]["messages"] == [turn]


# --- WS-09.F7: the ways in which the real one says no ----------------------------------------------------------------

def _converse(base, text="hello", **request):
    return httpx.post(f"{base}/model/m/converse", timeout=5,
                      json={"messages": [{"role": "user", "content": [{"text": text}]}], **request})


@pytest.mark.parametrize(("mode", "stop", "finish"), [
    ("cut", "max_tokens", "length"), ("filtered", "content_filtered", "content_filter"),
    ("refused", "content_filtered", "content_filter")])
def test_ws09_f7_it_can_cut_filter_and_refuse_on_both_routes(fake, mode, stop, finish):
    mod, base = fake
    httpx.post(f"{base}/__control/scenario", json={"mode": mode})
    said = "" if mode == "refused" else mod.FRAGMENT
    assert mod.FAKE_REPLY.startswith(mod.FRAGMENT) and mod.FAKE_REPLY != mod.FRAGMENT
    body = _converse(base).json()
    assert body["stopReason"] == stop
    assert "".join(block["text"] for block in body["output"]["message"]["content"]) == said
    choice = _chat(base, "hello").json()["choices"][0]
    assert (choice["finish_reason"], choice["message"]["content"]) == (finish, said)


def test_ws09_f7_a_reply_never_gets_longer_than_the_request_allows(fake):
    _, base = fake
    words = " ".join(f"w{n}" for n in range(30))
    httpx.post(f"{base}/__control/scenario", json={"mode": "reply", "content": words})
    cut = _converse(base, inferenceConfig={"maxTokens": 10}).json()
    assert cut["stopReason"] == "max_tokens" and cut["output"]["message"]["content"][0]["text"].split() == words.split()[:10]
    whole = _converse(base, inferenceConfig={"maxTokens": 30}).json()
    assert whole["stopReason"] == "end_turn" and whole["output"]["message"]["content"][0]["text"] == words
    assert whole["usage"]["outputTokens"] == 30


@pytest.mark.parametrize(("request_", "named"), [
    ({"inferenceConfig": {"maxTokens": 9, "temperature": 0.7}}, "temperature"),
    ({"inferenceConfig": {"maxTokens": 9, "topP": 0.9}}, "top_p"),
    ({"inferenceConfig": {"maxTokens": 9, "topK": 5}}, "topK"),
    ({"additionalModelRequestFields": {"top_k": 5}}, "top_k"),
    ({"additionalModelRequestFields": {"output_config": {"effort": "lots"}}}, "effort"),
    ({"somethingNew": 1}, "somethingNew"),
])
def test_ws09_f7_it_refuses_the_settings_that_present_models_refuse(fake, request_, named):
    _, base = fake
    refused = _converse(base, **request_)
    assert refused.status_code == 400 and refused.headers["x-amzn-ErrorType"] == "ValidationException"
    assert named in refused.json()["message"]


def test_ws09_f7_the_settings_of_a_request_are_recorded(fake):
    _, base = fake
    settings = {"inferenceConfig": {"maxTokens": 9}, "additionalModelRequestFields": {"output_config": {"effort": "low"}}}
    assert _converse(base, **settings).status_code == 200
    [recorded] = httpx.get(f"{base}/__control/requests").json()
    assert {name: recorded[name] for name in settings} == settings


async def test_ws09_f7_our_client_works_with_it_as_it_is_configured_by_default(fake):
    from services.shared.infrastructure.llm_client import (
        BedrockSettings,
        LLMClientSettings,
        LLMUnavailableError,
        UnifiedLLMClient,
    )
    mod, base = fake

    async def ask(**settings):
        async with UnifiedLLMClient(
            LLMClientSettings(_env_file=None, provider="bedrock"),
            bedrock_settings=BedrockSettings(model_id="fake-llm-model", endpoint_url=base, **settings),
        ) as client:
            try:
                return await client.generate("rules", "hello", task_type="therapy", max_tokens=100, repeat_if_cut=True)
            except LLMUnavailableError as e:
                return e.reason
    assert await ask() == await ask(effort="low") == mod.FAKE_REPLY
    assert await ask(send_temperature=True) == "setting_refused"
    for mode, reason in (("cut", "truncated"), ("filtered", "stopped"), ("refused", "stopped"), ("error", "provider_error")):
        httpx.post(f"{base}/__control/scenario", json={"mode": mode})
        assert await ask() == reason
    # A long answer that is cut once is whole when it gets twice the room.
    httpx.post(f"{base}/__control/scenario", json={"mode": "reply", "content": " ".join(["word"] * 150)})
    assert (await ask(reasoning_tokens=0)).split() == ["word"] * 150
