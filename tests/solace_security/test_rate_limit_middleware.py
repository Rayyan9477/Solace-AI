"""Phase B / API-2 (REV-24): rate-limiting middleware with Retry-After.

Rate limiting was entirely unimplemented — a full RateLimiter existed in
infrastructure/api_gateway but was wired into no app, and no middleware emitted 429 /
Retry-After. This proves the reusable RateLimitMiddleware enforces per-caller limits,
returns 429 + Retry-After when exceeded, keeps buckets isolated per principal, and
exempts health/infra paths.
"""
from __future__ import annotations

import asyncio
import sys
import time
from pathlib import Path
from types import SimpleNamespace

_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_ROOT / "src"))
sys.path.insert(0, str(_ROOT))

import pytest
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.testclient import TestClient
from structlog.testing import capture_logs

from infrastructure.api_gateway.rate_limiting import (
    RateLimiter,
    RateLimitPolicy,
    RateLimitWindow,
    RateLimitScope,
)
from solace_clinical import crisis_resources
from solace_security import rate_limit
from solace_security.rate_limit import RateLimitMiddleware, client_ip, set_refused_message_hook


def _limiter(limit: int) -> RateLimiter:
    limiter = RateLimiter()
    limiter.add_policy(
        RateLimitPolicy(
            name="test-per-user",
            limit=limit,
            window=RateLimitWindow.MINUTE,
            scope=RateLimitScope.CONSUMER,
            service_name="test-svc",
        )
    )
    return limiter


def _app(limiter: RateLimiter, **mw_kwargs) -> FastAPI:
    app = FastAPI()
    app.add_middleware(
        RateLimitMiddleware,
        limiter=limiter,
        service_name="test-svc",
        **mw_kwargs,
    )

    @app.get("/api/v1/thing")
    async def thing():
        return {"ok": True}

    @app.get("/health", include_in_schema=False)
    async def health():
        return {"status": "healthy"}

    @app.get("/docsearch")
    async def docsearch():
        # A business route that merely starts with "/docs" must NOT be auto-exempt.
        return {"ok": True}

    return app


def _by_user(request):
    return f"user:{request.headers.get('x-test-user', 'anon')}"


def test_requests_under_limit_pass_with_headers():
    client = TestClient(_app(_limiter(3), principal_resolver=_by_user))
    r = client.get("/api/v1/thing", headers={"x-test-user": "u1"})
    assert r.status_code == 200
    assert r.headers["X-RateLimit-Limit"] == "3"
    assert "X-RateLimit-Remaining" in r.headers


def test_request_over_limit_returns_429_with_retry_after():
    client = TestClient(_app(_limiter(2), principal_resolver=_by_user))
    assert client.get("/api/v1/thing", headers={"x-test-user": "u1"}).status_code == 200
    assert client.get("/api/v1/thing", headers={"x-test-user": "u1"}).status_code == 200
    third = client.get("/api/v1/thing", headers={"x-test-user": "u1"})
    assert third.status_code == 429
    assert "Retry-After" in third.headers
    assert int(third.headers["Retry-After"]) >= 1
    assert third.json()["error"]["code"] == "RATE_LIMIT_EXCEEDED"


def test_limits_are_isolated_per_principal():
    client = TestClient(_app(_limiter(2), principal_resolver=_by_user))
    # u1 exhausts its bucket
    client.get("/api/v1/thing", headers={"x-test-user": "u1"})
    client.get("/api/v1/thing", headers={"x-test-user": "u1"})
    assert client.get("/api/v1/thing", headers={"x-test-user": "u1"}).status_code == 429
    # u2 is unaffected
    assert client.get("/api/v1/thing", headers={"x-test-user": "u2"}).status_code == 200


def test_exempt_path_is_not_limited():
    client = TestClient(_app(_limiter(1), principal_resolver=_by_user))
    for _ in range(5):
        assert client.get("/health").status_code == 200


def test_liveness_probe_is_never_rate_limited():
    """A rate-limited liveness probe causes false 'unhealthy' -> restart storms. /live
    (like /health, /ready, /) must stay exempt even hammered far past the limit."""
    app = FastAPI()
    app.add_middleware(
        RateLimitMiddleware,
        limiter=_limiter(1),
        service_name="test-svc",
        principal_resolver=_by_user,
    )

    @app.get("/live", include_in_schema=False)
    async def live():
        return {"status": "alive"}

    @app.get("/ready", include_in_schema=False)
    async def ready():
        return {"status": "ready"}

    client = TestClient(app)
    for _ in range(10):
        assert client.get("/live").status_code == 200
        assert client.get("/ready").status_code == 200


def test_default_principal_ignores_spoofable_xff():
    # SECURITY: with no trusted proxy (default), X-Forwarded-For is IGNORED — a caller
    # rotating XFF must NOT mint fresh buckets. All requests key on the socket peer.
    client = TestClient(_app(_limiter(1)))
    assert client.get("/api/v1/thing", headers={"x-forwarded-for": "1.1.1.1"}).status_code == 200
    # Different spoofed XFF, same socket peer -> SAME bucket -> denied (not evaded).
    assert client.get("/api/v1/thing", headers={"x-forwarded-for": "2.2.2.2"}).status_code == 429


def test_trusted_proxy_hops_reads_genuine_client_from_xff():
    # Behind one trusted proxy, the genuine client is the rightmost XFF entry; distinct
    # real clients get distinct buckets, but the value cannot be spoofed from the left.
    client = TestClient(_app(_limiter(1), trusted_proxy_hops=1))
    assert client.get("/api/v1/thing", headers={"x-forwarded-for": "1.1.1.1"}).status_code == 200
    assert client.get("/api/v1/thing", headers={"x-forwarded-for": "1.1.1.1"}).status_code == 429
    assert client.get("/api/v1/thing", headers={"x-forwarded-for": "2.2.2.2"}).status_code == 200


def test_docs_prefix_route_is_not_exempt():
    # A route that merely starts with "/docs" is NOT the Swagger UI and must be limited.
    client = TestClient(_app(_limiter(1)))
    assert client.get("/docsearch").status_code == 200
    assert client.get("/docsearch").status_code == 429


def test_client_ip_default_ignores_xff():
    from starlette.requests import Request

    scope = {
        "type": "http", "headers": [(b"x-forwarded-for", b"9.9.9.9, 10.0.0.1")],
        "client": ("127.0.0.1", 5000),
    }
    # Default (no trusted proxy): ignore the spoofable header, use the socket peer.
    assert client_ip(Request(scope)) == "127.0.0.1"


def test_rate_limited_429_carries_cors_headers_when_cors_is_outermost():
    """G2 P3 regression: CORS must wrap the rate limiter so a 429 short-circuit still
    gets Access-Control-Allow-Origin — otherwise a cross-origin browser can't read it."""
    app = FastAPI()
    app.add_middleware(
        RateLimitMiddleware, limiter=_limiter(1), service_name="test-svc",
        principal_resolver=_by_user,
    )
    # CORS added LAST -> outermost, exactly like the orchestrator wiring.
    app.add_middleware(CORSMiddleware, allow_origins=["http://app.example"],
                       allow_methods=["*"], allow_headers=["*"])

    @app.get("/api/v1/thing")
    async def thing():
        return {"ok": True}

    client = TestClient(app)
    origin = {"origin": "http://app.example", "x-test-user": "u1"}
    assert client.get("/api/v1/thing", headers=origin).status_code == 200
    denied = client.get("/api/v1/thing", headers=origin)
    assert denied.status_code == 429
    assert denied.headers.get("access-control-allow-origin") == "http://app.example"
    assert "Retry-After" in denied.headers


def test_client_ip_one_trusted_hop_takes_rightmost():
    from starlette.requests import Request

    scope = {
        "type": "http", "headers": [(b"x-forwarded-for", b"9.9.9.9, 10.0.0.1")],
        "client": ("127.0.0.1", 5000),
    }
    # One trusted proxy appended "10.0.0.1" as the immediate client — take it, not the
    # attacker-controlled leftmost "9.9.9.9".
    assert client_ip(Request(scope), trusted_proxy_hops=1) == "10.0.0.1"


# --- the hook for a refused chat message (crisis-review F3) -------------------------------------------------------

CHAT = "/api/v1/orchestrator/chat"
BATCH = "/api/v1/orchestrator/batch"
SECRET = "synthetic private words"


class _DenyAll:
    def check_request(self, service_name, route_name, identifier):
        return SimpleNamespace(allowed=False, policy_name="p", to_headers=lambda: {"Retry-After": "7"})


class _Hook:
    """Notes what it gets, and answers with ``extra`` or fails."""

    def __init__(self, extra=None, exc: Exception | None = None, seconds: float = 0.0):
        self.extra, self.exc, self.seconds = extra, exc, seconds
        self.bodies: list[bytes | None] = []

    async def __call__(self, request, read_body):
        self.bodies.append(await read_body())
        await asyncio.sleep(self.seconds)
        if self.exc:
            raise self.exc
        return self.extra


def _refusing(hook, limiter=None, max_body_bytes: int = 1000, **more) -> FastAPI:
    app = FastAPI()
    app.add_middleware(RateLimitMiddleware, limiter=limiter or _DenyAll(), service_name="orchestrator-service")
    if hook is not None:
        set_refused_message_hook(app, hook, max_body_bytes=max_body_bytes, **more)

    @app.post(CHAT)
    async def chat(body: dict):
        return body

    return app


def _is_static_refusal(denied) -> bool:
    body = denied.json()
    return (denied.status_code == 429 and denied.headers["Retry-After"] == "7"
            and body["error"]["code"] == "RATE_LIMIT_EXCEEDED" and body["crisis_resources"] == crisis_resources())


@pytest.mark.parametrize("path", [CHAT, CHAT + "/", BATCH])
def test_the_hook_gets_a_refused_message_once_and_adds_to_the_429(path):
    hook = _Hook({"crisis": {"level": "HIGH"}})
    denied = TestClient(_refusing(hook)).post(path, content=b'{"message": "x"}')
    assert _is_static_refusal(denied) and denied.json()["crisis"] == {"level": "HIGH"}
    assert hook.bodies == [b'{"message": "x"}']


def test_the_hook_cannot_replace_the_error_or_the_resources():
    hook = _Hook({"error": None, "crisis_resources": [], "crisis": None})
    denied = TestClient(_refusing(hook)).post(CHAT, content=b"{}")
    assert _is_static_refusal(denied) and denied.json()["crisis"] is None


@pytest.mark.parametrize("hook", [None, _Hook(None), _Hook({})])
def test_a_hook_that_adds_nothing_leaves_the_429_as_it_is(hook):
    denied = TestClient(_refusing(hook)).post(CHAT, content=b"{}")
    assert _is_static_refusal(denied) and set(denied.json()) == {"error", "crisis_resources", "resources_version"}


def test_the_hook_does_not_run_for_a_request_that_is_served_or_carries_no_message():
    hook = _Hook({"crisis": None})
    served = TestClient(_refusing(hook, _limiter(1)))
    assert served.post(CHAT, json={"message": "x"}).json() == {"message": "x"}
    refused = TestClient(_refusing(hook))
    assert refused.get(CHAT).status_code == refused.post("/api/v1/thing", json={}).status_code == 429
    assert hook.bodies == []


@pytest.mark.parametrize("exc", [RuntimeError(SECRET), RecursionError(SECRET), TimeoutError(SECRET)])
def test_a_failing_hook_leaves_the_429_and_is_logged_loudly(monkeypatch, exc):
    with capture_logs() as logs:
        denied = TestClient(_refusing(_Hook(exc=exc))).post(CHAT, content=b"{}")
    assert _is_static_refusal(denied) and "crisis" not in denied.json()
    [failed] = [entry for entry in logs if entry["event"] == "rate_limit_refused_message_not_screened"]
    assert failed["log_level"] == "critical" and failed["error_type"] == type(exc).__name__
    assert SECRET not in repr(logs)


@pytest.mark.parametrize("extra", ["text", {"crisis": object()}, {1: SECRET, "x": {1, 2}}])
def test_a_hook_whose_answer_is_unusable_leaves_the_429(extra):
    with capture_logs() as logs:
        denied = TestClient(_refusing(_Hook(extra))).post(CHAT, content=b"{}")
    assert _is_static_refusal(denied)
    assert [e["log_level"] for e in logs if e["event"] == "rate_limit_refused_message_not_screened"] == ["critical"]


def test_a_hanging_hook_does_not_hold_the_429(monkeypatch):
    monkeypatch.setattr(rate_limit, "_REFUSED_HOOK_SECONDS", 0.2)
    started = time.monotonic()
    with capture_logs() as logs:
        denied = TestClient(_refusing(_Hook({"crisis": None}, seconds=30))).post(CHAT, content=b"{}")
    assert _is_static_refusal(denied) and time.monotonic() - started < 10
    assert any(e["event"] == "rate_limit_refused_message_not_screened" for e in logs)


@pytest.mark.parametrize("hook, told", [(_Hook(exc=RuntimeError(SECRET)), 1), (_Hook("text"), 1), (_Hook(None), 0)],
                         ids=["fails", "unusable", "works"])
def test_the_service_is_told_of_each_message_that_the_critical_line_is_about(hook, told):
    """The line names nobody: the service can keep who it was."""
    requests = []
    with capture_logs() as logs:
        denied = TestClient(_refusing(hook, on_failure=requests.append)).post(CHAT, content=b"{}")
    assert _is_static_refusal(denied) and [request.url.path for request in requests] == [CHAT] * told
    assert sum(e["event"] == "rate_limit_refused_message_not_screened" for e in logs) == told


def test_the_429_does_not_depend_on_what_the_service_does_then():
    def broken(request):
        raise RuntimeError(SECRET)

    with capture_logs() as logs:
        denied = TestClient(_refusing(_Hook(exc=ValueError(SECRET)), on_failure=broken)).post(CHAT, content=b"{}")
    assert _is_static_refusal(denied) and SECRET not in repr(logs)
    assert [(e["log_level"], e["event"], e["error_type"]) for e in logs if "error_type" in e] == [
        ("critical", "rate_limit_refused_message_not_screened", "ValueError"),
        ("error", "rate_limit_refused_message_not_noted", "RuntimeError")]


async def _refuse_raw(app, received, headers=()):
    """One POST to the chat route on plain ASGI; the messages come from ``received``. Returns the ones sent back."""
    sent = []

    async def send(message):
        sent.append(message)

    scope = {"type": "http", "http_version": "1.1", "method": "POST", "path": CHAT, "raw_path": CHAT.encode(),
             "query_string": b"", "root_path": "", "scheme": "http", "headers": list(headers),
             "client": ("192.0.2.1", 5000), "server": ("edge", 80), "state": {}}
    await app(scope, received, send)
    return sent


def _received(*messages):
    left = list(messages)

    async def receive():
        if not left:
            await asyncio.sleep(30)
        return left.pop(0)

    receive.left = left
    return receive


def _chunk(body: bytes, more: bool):
    return {"type": "http.request", "body": body, "more_body": more}


async def test_the_hook_reads_a_body_in_pieces_up_to_the_limit():
    hook = _Hook({})
    sent = await _refuse_raw(_refusing(hook), _received(_chunk(b"a" * 600, True), _chunk(b"b" * 400, False)))
    assert sent[0]["status"] == 429 and hook.bodies == [b"a" * 600 + b"b" * 400]


async def test_a_body_that_says_it_is_over_the_limit_is_not_read():
    hook, received = _Hook({}), _received(_chunk(b"a" * 1001, False))
    with capture_logs() as logs:
        sent = await _refuse_raw(_refusing(hook), received, [(b"content-length", b"1001")])
    assert sent[0]["status"] == 429 and hook.bodies == [None] and len(received.left) == 1
    assert [e["reason"] for e in logs if e["event"] == "rate_limit_refused_body_not_read"] == ["too_large"]



@pytest.mark.parametrize("asked, size, read", [(500, 500, True), (500, 501, False), (5000, 1000, True), (5000, 1001, False)])
async def test_a_hook_may_ask_for_a_smaller_body_but_not_for_a_larger_one(asked, size, read):
    bodies = []

    async def hook(request, read_body):
        bodies.append(await read_body(asked))

    for headers in ([], [(b"content-length", str(size).encode())]):
        sent = await _refuse_raw(_refusing(hook), _received(_chunk(b"a" * size, False)), headers)
        assert sent[0]["status"] == 429 and bodies.pop() == (b"a" * size if read else None)


@pytest.mark.parametrize("headers", [[], [(b"content-length", b"5")], [(b"content-length", b"many")]])
async def test_a_body_that_grows_over_the_limit_is_dropped(headers):
    hook = _Hook({})
    received = _received(*[_chunk(b"a" * 600, True)] * 5)
    with capture_logs() as logs:
        sent = await _refuse_raw(_refusing(hook), received, headers)
    assert sent[0]["status"] == 429 and hook.bodies == [None] and len(received.left) == 3
    assert [e["reason"] for e in logs if e["event"] == "rate_limit_refused_body_not_read"] == ["too_large"]


async def test_a_body_that_never_ends_is_given_up(monkeypatch):
    monkeypatch.setattr(rate_limit, "_REFUSED_BODY_SECONDS", 0.2)
    hook, started = _Hook({}), time.monotonic()
    with capture_logs() as logs:
        sent = await _refuse_raw(_refusing(hook), _received(_chunk(b"a", True)))
    assert sent[0]["status"] == 429 and hook.bodies == [None] and time.monotonic() - started < 10
    assert [e["reason"] for e in logs if e["event"] == "rate_limit_refused_body_not_read"] == ["timeout"]


async def test_a_client_that_leaves_while_it_sends_is_no_failure():
    hook = _Hook({})
    with capture_logs() as logs:
        sent = await _refuse_raw(_refusing(hook), _received(_chunk(b"a", True), {"type": "http.disconnect"}))
    assert sent[0]["status"] == 429 and hook.bodies == [None]
    assert [e["reason"] for e in logs if e["event"] == "rate_limit_refused_body_not_read"] == ["client_left"]
    assert not any(e["log_level"] == "critical" for e in logs)


async def test_a_hook_that_wants_no_body_reads_none():
    async def hook(request, read_body):
        return None

    received = _received(_chunk(b"a", True))
    sent = await _refuse_raw(_refusing(hook), received)
    assert sent[0]["status"] == 429 and len(received.left) == 1


def test_a_hand_mounted_limiter_reports_a_dead_backend_under_the_one_event_name():
    class Down:
        def check_request(self, service_name, route_name, identifier):
            raise ConnectionError(SECRET)

    hook = _Hook({})
    with capture_logs() as logs:
        assert TestClient(_refusing(hook, Down())).post(CHAT, json={"message": "x"}).status_code == 200
    [entry] = [entry for entry in logs if entry["event"].startswith("rate_limit")]
    assert entry == {"event": "rate_limit_backend_unavailable", "log_level": "warning", "auth_route": False,
                     "service": "orchestrator-service", "error_type": "ConnectionError"}
    assert hook.bodies == []
