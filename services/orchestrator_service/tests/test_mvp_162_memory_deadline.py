"""MVP-162: a hung memory service costs at most the node timeout; HALF_OPEN admits one probe."""
from __future__ import annotations

import asyncio
import json

import httpx
import pytest
from structlog.testing import capture_logs

from services.orchestrator_service.src.infrastructure import clients as cl
from services.orchestrator_service.src.infrastructure.clients import CircuitBreaker, CircuitState
from services.orchestrator_service.src.langgraph import memory_node
from services.orchestrator_service.src.langgraph.memory_node import (
    MemoryNodeSettings,
    MemoryRetrievalNode,
)
from services.orchestrator_service.src.langgraph.state_schema import create_initial_state

USER = "8a3f0d4e-0000-4000-8000-000000000001"
SESSION = "5c1d2e3f-0000-4000-8000-000000000004"
TURN = "4b6f1c2a-0000-4000-8000-000000000002"


@pytest.fixture(autouse=True)
def headers(monkeypatch):
    async def fake(target, *, on_behalf_of=None):
        return {"Authorization": f"Bearer obo-{target}-{on_behalf_of}"}
    monkeypatch.setattr(memory_node, "service_auth_headers", fake, raising=False)
    monkeypatch.setattr(cl, "service_auth_headers", fake, raising=False)


def _served(monkeypatch, handler):
    seen = []

    async def record(req):
        seen.append(req)
        return await handler(req)
    real = httpx.AsyncClient
    monkeypatch.setattr(httpx, "AsyncClient", lambda *a, **k: real(*a, **{**k, "transport": httpx.MockTransport(record)}))
    return seen


async def _hang(req):
    await asyncio.sleep(3600)
    return httpx.Response(200, json={})


def _state():
    return create_initial_state(USER, SESSION, "hello", turn_id=TURN)


def test_mvp_162_hung_memory_costs_at_most_the_node_timeout(monkeypatch, in_virtual_time):
    seen = _served(monkeypatch, _hang)
    out, seconds = in_virtual_time(lambda: MemoryRetrievalNode(MemoryNodeSettings(timeout_seconds=1.0)).process(_state()))
    assert 0.9 <= seconds < 1.5
    assert len(seen) == 1, "the time went by before the service was asked"
    assert out["memory_context"]["fallback_mode"] is True and out["degraded"] == ["memory_unavailable"]


@pytest.mark.asyncio
async def test_mvp_162_a_memory_service_that_keeps_hanging_is_not_waited_for_on_every_turn(monkeypatch):
    seen = _served(monkeypatch, _hang)
    node = MemoryRetrievalNode(MemoryNodeSettings.model_construct(timeout_seconds=0.05))
    for _ in range(5):
        await node.process(_state())
    out = await node.process(_state())
    assert len(seen) == 5, "a call that timed out does not count for the circuit breaker"
    assert out["degraded"] == ["memory_unavailable"]


@pytest.mark.asyncio
@pytest.mark.parametrize("status", [403, 500])
async def test_mvp_162_an_answer_that_is_no_context_is_reported_and_asked_once(monkeypatch, status):
    async def refuse(req):
        return httpx.Response(status, json={"detail": "hunter2"})
    seen = _served(monkeypatch, refuse)
    with capture_logs() as logs:
        out = await MemoryRetrievalNode(MemoryNodeSettings()).process(_state())
    assert out["degraded"] == ["memory_unavailable"] and len(seen) == 1
    assert "hunter2" not in f"{out}{logs}"


@pytest.mark.asyncio
async def test_mvp_162_the_request_and_a_good_answer(monkeypatch):
    async def answer(req):
        return httpx.Response(200, json={"assembled_context": "The user has a dog.", "total_tokens": 7})
    seen = _served(monkeypatch, answer)
    out = await MemoryRetrievalNode(MemoryNodeSettings(token_budget=5000)).process(_state())
    assert out["assembled_context"] == "The user has a dog." and "degraded" not in out
    [req] = seen
    assert (req.method, req.url.path) == ("POST", "/api/v1/memory/context")
    assert json.loads(req.content) == {"user_id": USER, "session_id": SESSION, "current_message": "hello", "token_budget": 5000,
                                       "summarize_previous": True}  # WS-15.F5
    assert req.headers["Authorization"] == f"Bearer obo-memory-service-{USER}"
    assert req.headers["Idempotency-Key"] == f"{TURN}:memory:context"


@pytest.mark.asyncio
async def test_mvp_162_retrieval_that_is_switched_off_is_not_reported_as_an_outage(monkeypatch):
    seen = _served(monkeypatch, _hang)
    out = await MemoryRetrievalNode(MemoryNodeSettings(enable_retrieval=False)).process(_state())
    assert "degraded" not in out and out["memory_context"]["fallback_mode"] is True and seen == []


@pytest.mark.asyncio
async def test_mvp_162_a_node_that_cannot_be_built_is_reported(monkeypatch):
    monkeypatch.setenv("ORCHESTRATOR_MEMORY_NODE_TIMEOUT_SECONDS", "soon")
    out = await memory_node.memory_retrieval_node(_state())
    assert out["degraded"] == ["memory_unavailable"]


@pytest.mark.asyncio
async def test_mvp_162_a_client_that_cannot_be_built_costs_the_memory_only(monkeypatch):
    def broken(service):
        raise RuntimeError("no memory client: hunter2")
    monkeypatch.setattr(memory_node, "agent_client", broken, raising=False)
    with capture_logs() as logs:
        out = await memory_node.memory_retrieval_node(_state())
    assert out["degraded"] == ["memory_unavailable"]
    assert "hunter2" not in f"{out}{logs}"


@pytest.mark.asyncio
async def test_mvp_162_half_open_admits_a_single_probe():
    cb = CircuitBreaker(failure_threshold=1, recovery_timeout=0)
    await cb.record_failure()
    assert sorted(await asyncio.gather(*(cb.allow_request() for _ in range(3)))) == [False, False, True]


@pytest.mark.asyncio
async def test_mvp_162_the_probe_decides_what_comes_next():
    cb = CircuitBreaker(failure_threshold=1, recovery_timeout=0)
    await cb.record_failure()
    assert await cb.allow_request() is True and cb.state == CircuitState.HALF_OPEN
    await cb.record_failure()
    assert cb.state == CircuitState.OPEN
    assert await cb.allow_request() is True, "a new probe after the recovery time"
    await cb.record_success()
    assert [await cb.allow_request() for _ in range(3)] == [True] * 3


@pytest.mark.asyncio
async def test_mvp_162_a_probe_without_a_result_lets_the_next_one_in():
    cb = CircuitBreaker(failure_threshold=1, recovery_timeout=0)
    await cb.record_failure()
    assert await cb.allow_request() is True
    cb.release_probe()
    assert [await cb.allow_request() for _ in range(2)] == [True, False]


@pytest.mark.asyncio
async def test_mvp_162_a_probe_that_gets_a_4xx_lets_the_next_call_in(monkeypatch):
    status = [503, 404, 200]

    async def answer(req):
        return httpx.Response(status.pop(0), json={})
    _served(monkeypatch, answer)
    client = cl.AgentHttpClient(service="memory-service", base_url="http://memory-service:8005", timeout_seconds=1.0)
    client._breaker = CircuitBreaker(failure_threshold=1, recovery_timeout=0)
    assert [(await client.post_json("/x", {}, user_id=USER)).status_code for _ in range(3)] == [503, 404, 200]
