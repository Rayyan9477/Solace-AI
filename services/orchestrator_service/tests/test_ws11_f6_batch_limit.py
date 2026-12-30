"""WS-11.F6 (AUD-WS-07-1, AUD-H7-7): each message of a batch counts against the limit of the chat."""
from __future__ import annotations

import asyncio
import time
from types import SimpleNamespace

import httpx
import pytest
from fastapi.testclient import TestClient
from prometheus_client import REGISTRY

from services.orchestrator_service.src import api
from services.orchestrator_service.src.agents import configure_agent_runtime
from services.orchestrator_service.src.infrastructure.clients import ServiceClientFactory
from services.orchestrator_service.src.langgraph import crisis_screen as cs
from services.orchestrator_service.tests.test_mvp_168_batch_limits import (
    BASE,
    CALM,
    CRITICAL,
    HIGH,
    OTHER,
    THREAD,
    USER,
    FakeBuilder,
    FakeWriter,
    InMemoryThreadRegistry,
    _app,
    _said,
)
from solace_security import rate_limit

CHAT, BATCH = f"{BASE}/chat", f"{BASE}/batch"

pytestmark = pytest.mark.timeout(60, func_only=True)


@pytest.fixture(scope="module", autouse=True)
def warm_lexicon():
    cs.warm_up()


def _limited(builder, *, limiter=None, **app):
    """The app behind the real limiter, which counts in memory; everybody is one user."""
    made = _app(builder, **app)
    made.add_middleware(
        rate_limit.RateLimitMiddleware, limiter=limiter or rate_limit.build_rate_limiter("orchestrator-service", redis_client=None),
        service_name="orchestrator-service", principal_resolver=lambda request: f"user:{USER}",
        route_resolver=lambda request: rate_limit.classify_route(request.url.path)[0])
    return TestClient(made)


def _codes(answer):
    return [item["error"]["code"] if "error" in item else "ok" for item in answer.json()]


def test_ws_11_f6_thirty_messages_a_minute_however_they_are_sent():
    client = _limited(FakeBuilder())
    assert [client.post(CHAT, json={"message": CALM}).status_code for _ in range(8)] == [200] * 8
    for _ in range(2):
        assert _codes(client.post(BATCH, json=_said(*[CALM] * 10))) == ["ok"] * 10
    assert _codes(client.post(BATCH, json=_said(*[CALM] * 5))) == ["ok"] * 2 + ["RATE_LIMIT_EXCEEDED"] * 3
    assert client.post(CHAT, json={"message": CALM}).status_code == 429


def test_ws_11_f6_a_message_over_the_limit_is_screened_and_shown_the_resources(monkeypatch):
    monkeypatch.setenv("RATE_LIMIT_OVERRIDES_JSON", '{"chat-message": 1}')
    builder, writer = FakeBuilder(), FakeWriter()
    with _limited(builder, writer=writer) as client:
        answer = client.post(BATCH, json=_said(CALM, HIGH, CRITICAL))
        client.portal.call(api.finish_memory_writes)
    calm, high, critical = answer.json()
    assert answer.status_code == 200 and critical["response"] == f"to {CRITICAL}"  # the most urgent one gets the turn
    assert calm["error"]["code"] == high["error"]["code"] == "RATE_LIMIT_EXCEEDED"
    assert "crisis" not in calm and high["crisis"]["level"] == "HIGH"
    assert builder.order == [CRITICAL] and {kw["message"] for kw in builder.refused} == {CALM, HIGH}
    assert [said for said, *_ in writer.written] == [CRITICAL]


def test_ws_11_f6_a_thread_of_somebody_else_keeps_its_own_error(monkeypatch):
    monkeypatch.setenv("RATE_LIMIT_OVERRIDES_JSON", '{"chat-message": 1}')
    registry = InMemoryThreadRegistry()
    client = _limited(FakeBuilder(), registry=registry)
    asyncio.run(registry.bind_or_verify(thread_id=THREAD, user_id=OTHER, session_id="s", channel="rest"))
    answer = client.post(BATCH, json=[{"message": CALM}, {"message": CALM, "thread_id": THREAD}])
    assert _codes(answer) == ["ok", "THREAD_NOT_FOUND"]


def test_ws_11_f6_a_refused_message_with_a_crisis_has_its_audit_row(monkeypatch):
    monkeypatch.setenv("RATE_LIMIT_OVERRIDES_JSON", '{"chat-message": 1}')
    shown = []
    monkeypatch.setattr(api._AuditTrail, "shown_crisis", lambda self, code, status=None: shown.append((code, status)))
    _limited(FakeBuilder()).post(BATCH, json=_said(CRITICAL, HIGH, CALM))
    assert shown == [("RATE_LIMIT_EXCEEDED", 200)]


def test_ws_11_f6_a_limiter_that_is_down_refuses_no_message():
    class GoesDown:
        def __init__(self, after):
            self.left, self.calls = after, 0

        async def check_request_async(self, *args):
            self.calls, self.left = self.calls + 1, self.left - 1
            if self.left < 0:
                raise ConnectionError("redis://synthetic")
            return SimpleNamespace(allowed=True, to_headers=dict)
    labels = {"service": "orchestrator-service"}
    for after in (0, 1, 3):  # at the request, at its first message, at a later one: the others do not wait for it too
        before = REGISTRY.get_sample_value("solace_rate_limit_backend_errors_total", labels) or 0.0
        limiter = GoesDown(after)
        assert _codes(_limited(FakeBuilder(), limiter=limiter).post(BATCH, json=_said(*[CALM] * 10))) == ["ok"] * 10
        assert limiter.calls == after + 1
        assert REGISTRY.get_sample_value("solace_rate_limit_backend_errors_total", labels) == before + 1


def test_ws_11_f6_a_slow_limiter_holds_up_no_crisis_message():
    class Slow:
        async def check_request_async(self, service, route, identifier):
            await asyncio.sleep(0.4 if route else 0)
            return SimpleNamespace(allowed=True, to_headers=dict)
    started = time.monotonic()
    assert _codes(_limited(FakeBuilder(), limiter=Slow()).post(BATCH, json=_said(CRITICAL, *[CALM] * 9))) == ["ok"] * 10
    assert time.monotonic() - started < 2.5


def test_ws_11_f6_without_a_limiter_every_message_gets_its_turn():
    configure_agent_runtime(clients=ServiceClientFactory(httpx.MockTransport(lambda request: httpx.Response(503))))
    assert _codes(TestClient(_app(FakeBuilder())).post(BATCH, json=_said(*[CALM] * 10))) == ["ok"] * 10
