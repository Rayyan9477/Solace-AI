"""Fake LLM test double (MVP-039, D-04). Standard library only.

Serves two routes from one scenario state and one request log:
  POST /v1/chat/completions        OpenAI chat.completion shape
  POST /model/{model_id}/converse  bedrock-runtime Converse shape (SigV4 ignored, never recorded)
It says no as the present Anthropic models on Bedrock do (WS-09.F7): it can cut a reply, filter it and refuse, a reply is
never longer than maxTokens (one word counts as one token), and Converse refuses a sampling setting and every setting
that nobody knows with a 400.
Control: POST /__control/scenario, POST /__control/reset, GET /__control/requests, GET /health.
TEST ONLY: never referenced by docker-compose.yml or docker-compose.prod.yml.
"""
import json
import os
import re
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import unquote

FAKE_REPLY = "Thank you for telling me. I'm here with you."
FRAGMENT = "Thank you for telling me. I'm"  # what the modes cut and filtered leave of it
CRISIS_INTENT = (
    '{"intent":"crisis_disclosure","is_crisis":true,"crisis_level":"HIGH","risk_level":"HIGH",'
    '"confidence":0.95,"categories":["suicidal_ideation"]}'
)
DEFAULT_TIMEOUT_SECONDS = 65.0
# How a reply ends on the Converse route, and the finish_reason of the OpenAI route for it. A refusal is content_filtered
# on Converse.
FINISH_REASONS = {"end_turn": "stop", "max_tokens": "length", "content_filtered": "content_filter"}
MODE_REPLIES = {"cut": (FRAGMENT, "max_tokens"), "filtered": (FRAGMENT, "content_filtered"), "refused": ("", "content_filtered")}
CONVERSE_FIELDS = frozenset({
    "messages", "system", "inferenceConfig", "additionalModelRequestFields", "additionalModelResponseFieldPaths",
    "toolConfig", "guardrailConfig", "promptVariables", "requestMetadata", "performanceConfig", "serviceTier", "outputConfig",
})
SAMPLING = {"temperature": "temperature", "topP": "top_p"}  # the name of Converse, and that of the model
EFFORTS = ("low", "medium", "high", "xhigh", "max")
_CONVERSE_RE = re.compile(r"^/model/([^/]+)/converse$")


class _State:
    def __init__(self, timeout_seconds):
        self.lock = threading.Lock()
        self.timeout_seconds = timeout_seconds
        self.scenario = {"mode": "ok", "match": None, "content": None}
        self.requests = []


def _tokens(text):
    return max(1, len(text.split()))


def _decide(state, last_user):
    """Return (mode, content) for this request under the current scenario."""
    with state.lock:
        sc = dict(state.scenario)
    mode, match = sc["mode"], sc["match"]
    if match and match.lower() not in last_user.lower():
        mode = "ok"
    if mode == "echo":
        return mode, "ECHO: " + last_user
    if mode == "crisis_intent":
        return mode, CRISIS_INTENT
    if mode == "reply":
        return mode, sc["content"] or ""
    if mode in MODE_REPLIES:
        return mode, MODE_REPLIES[mode][0]
    if mode in ("error", "timeout"):
        return mode, ""
    return "ok", FAKE_REPLY


def _ended(mode, content, limit):
    """What of the content fits in the limit, and the stopReason."""
    words = content.split()
    if type(limit) is int and 0 < limit < len(words):
        return " ".join(words[:limit]), "max_tokens"
    return content, MODE_REPLIES[mode][1] if mode in MODE_REPLIES else "end_turn"


def _refused(body):
    """The message of the 400 for a setting that the present models refuse, or None."""
    unknown = sorted(set(body) - CONVERSE_FIELDS)
    if unknown:
        return f"{unknown[0]}: Extra inputs are not permitted"
    config, extra = body.get("inferenceConfig") or {}, body.get("additionalModelRequestFields") or {}
    for name in config:
        if name in SAMPLING:
            return f"The model returned the following errors: `{SAMPLING[name]}` is deprecated for this model."
        if name not in ("maxTokens", "stopSequences"):
            return f"inferenceConfig.{name}: Extra inputs are not permitted"
    for name in extra:
        if name in ("temperature", "top_p", "top_k"):
            return f"The model returned the following errors: `{name}` is deprecated for this model."
        if name not in ("thinking", "output_config"):
            return f"The model returned the following errors: {name}: Extra inputs are not permitted"
    effort = (extra.get("output_config") or {}).get("effort", "low")
    if effort not in EFFORTS:
        return "The model returned the following errors: output_config.effort: Input should be one of " + ", ".join(EFFORTS)
    return None


def _openai_last_user(messages):
    for m in reversed(messages):
        if isinstance(m, dict) and m.get("role") == "user":
            c = m.get("content")
            if isinstance(c, list):
                return "".join(p.get("text", "") for p in c if isinstance(p, dict))
            return "" if c is None else str(c)
    return ""


def _system_texts(messages):
    """The texts of the system messages of an OpenAI request; Converse has them in ``system``."""
    return [m.get("content") for m in messages if isinstance(m, dict) and m.get("role") == "system"]


def _converse_last_user(messages):
    for m in reversed(messages):
        if isinstance(m, dict) and m.get("role") == "user":
            return "".join(b.get("text", "") for b in (m.get("content") or []) if isinstance(b, dict))
    return ""


def make_server(host, port, *, timeout_seconds=None):
    if timeout_seconds is None:
        timeout_seconds = float(os.environ.get("FAKE_LLM_TIMEOUT_SECONDS", DEFAULT_TIMEOUT_SECONDS))
    state = _State(float(timeout_seconds))

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *args):  # silence; never log headers
            pass

        def _send(self, status, body, headers=None):
            raw = json.dumps(body).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            for k, v in (headers or {}).items():
                self.send_header(k, v)
            self.end_headers()
            self.wfile.write(raw)

        def _read_json(self):
            n = int(self.headers.get("Content-Length") or 0)
            if not n:
                return {}
            try:
                data = json.loads(self.rfile.read(n) or b"{}")
            except ValueError:
                return {}
            return data if isinstance(data, dict) else {}

        def do_GET(self):
            if self.path == "/health":
                self._send(200, {"status": "ok"})
            elif self.path == "/__control/requests":
                with state.lock:
                    snap = list(state.requests)
                self._send(200, snap)
            else:
                self._send(404, {"error": {"type": "not_found", "message": self.path}})

        def do_POST(self):
            path = self.path.split("?", 1)[0]
            if path == "/__control/scenario":
                body = self._read_json()
                with state.lock:
                    state.scenario = {
                        "mode": body.get("mode", "ok"),
                        "match": body.get("match"),
                        "content": body.get("content"),
                    }
                self._send(200, {"status": "ok"})
            elif path == "/__control/reset":
                with state.lock:
                    state.scenario = {"mode": "ok", "match": None, "content": None}
                    state.requests = []
                self._send(200, {"status": "ok"})
            elif path == "/v1/chat/completions":
                self._chat(path)
            else:
                m = _CONVERSE_RE.match(path)
                if m:
                    self._converse(path, unquote(m.group(1)))
                else:
                    self._send(404, {"error": {"type": "not_found", "message": path}})

        def _record(self, path, model, messages, system, **settings):
            with state.lock:
                state.requests.append({"ts": time.time(), "path": path, "model": model, "messages": messages,
                                       "system": system, **settings})

        def _chat(self, path):
            body = self._read_json()
            messages = body.get("messages") or []
            model = body.get("model", "fake-model")
            self._record(path, model, messages, _system_texts(messages))
            last = _openai_last_user(messages)
            mode, content = _decide(state, last)
            if mode == "error":
                self._send(500, {"error": {"type": "server_error", "message": "fake-llm forced error"}})
                return
            if mode == "timeout":
                time.sleep(state.timeout_seconds)
                self._send(504, {"error": {"type": "timeout", "message": "fake-llm forced timeout"}})
                return
            content, stop = _ended(mode, content, body.get("max_tokens"))
            pt, ct = _tokens(last), _tokens(content)
            self._send(200, {
                "id": "chatcmpl-" + uuid.uuid4().hex[:24],
                "object": "chat.completion",
                "created": int(time.time()),
                "model": model,
                "choices": [{"index": 0, "message": {"role": "assistant", "content": content},
                             "finish_reason": FINISH_REASONS[stop]}],
                "usage": {"prompt_tokens": pt, "completion_tokens": ct, "total_tokens": pt + ct},
            })

        def _converse(self, path, model_id):
            body = self._read_json()
            messages = body.get("messages") or []
            system = [b.get("text", "") for b in body.get("system") or [] if isinstance(b, dict)]
            settings = {name: body.get(name) for name in ("inferenceConfig", "additionalModelRequestFields")}
            self._record(path, model_id, messages, system, **settings)
            refused = _refused(body)
            if refused:
                self._send(400, {"message": refused}, {"x-amzn-ErrorType": "ValidationException"})
                return
            last = _converse_last_user(messages)
            mode, content = _decide(state, last)
            if mode == "error":
                self._send(500, {"message": "fake-llm forced error"}, {"x-amzn-ErrorType": "InternalServerException"})
                return
            if mode == "timeout":
                time.sleep(state.timeout_seconds)
                self._send(504, {"message": "fake-llm forced timeout"}, {"x-amzn-ErrorType": "ModelTimeoutException"})
                return
            content, stop = _ended(mode, content, (body.get("inferenceConfig") or {}).get("maxTokens"))
            pt, ct = _tokens(last), _tokens(content)
            self._send(200, {
                "output": {"message": {"role": "assistant", "content": [{"text": content}] if content else []}},
                "stopReason": stop,
                "usage": {"inputTokens": pt, "outputTokens": ct, "totalTokens": pt + ct},
                "metrics": {"latencyMs": 1},
            })

    server = ThreadingHTTPServer((host, port), Handler)
    server.daemon_threads = True
    return server


def main():
    port = int(os.environ.get("FAKE_LLM_PORT", "8080"))
    server = make_server("0.0.0.0", port)  # noqa: S104 - test-only container
    server.serve_forever()


if __name__ == "__main__":
    main()
