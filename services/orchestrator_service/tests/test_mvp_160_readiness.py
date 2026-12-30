"""MVP-160: readiness reflects the graph and reports the LLM and peers without making them fatal."""
from __future__ import annotations
import asyncio
import pathlib
import time
from contextlib import asynccontextmanager
from types import SimpleNamespace
import httpx
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from structlog.testing import capture_logs
from services.orchestrator_service.src import api
from services.orchestrator_service.src.config import ServiceEndpoints
from solace_infrastructure.runtime import (
    ServiceRuntime,
    ServiceRuntimeSpec,
    StartupDependencyError,
    create_service_app,
    stop_service_runtime,
)

MAIN = pathlib.Path(__file__).resolve().parents[1] / "src" / "main.py"
PEER_URLS = {
    "peer:safety-service": "http://safety-service:8002",
    "peer:therapy-service": "http://therapy-service:8006",
    "peer:diagnosis-service": "http://diagnosis-service:8004",
    "peer:memory-service": "http://memory-service:8005",
    "peer:personality-service": "http://personality-service:8007",
}


class FakeRuntime:
    def __init__(self):
        self.checks = {}

    def register_readiness_check(self, name, check, *, critical=True):
        self.checks[name] = (check, critical)


class CompiledStub:
    def get_compiled_graph(self):
        return object()


class BrokenGraph:
    def get_compiled_graph(self):
        raise RuntimeError("synthetic graph failure http://user:secret@host/")


class GatedLLM:
    async def readiness(self):
        return (False, "disabled: LLM_PHI_EGRESS_APPROVED is false")


def _http(handler):
    return httpx.AsyncClient(transport=httpx.MockTransport(handler))


def _endpoints(**changed):
    urls = {f"{name.removeprefix('peer:').replace('-', '_')}_url": url for name, url in PEER_URLS.items()}
    return ServiceEndpoints(**{**urls, **changed})


# --- the brief ------------------------------------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_mvp_160_graph_is_critical_llm_and_peers_are_not():
    from services.orchestrator_service.src.main import register_orchestrator_readiness
    rt = FakeRuntime()
    http = _http(lambda r: httpx.Response(503))
    register_orchestrator_readiness(rt, graph_builder=CompiledStub(), llm_client=None, http=http, endpoints=ServiceEndpoints())
    assert rt.checks["graph"][1] is True and rt.checks["llm"][1] is False
    peers = {n for n in rt.checks if n.startswith("peer:")}
    assert peers == set(PEER_URLS)
    assert all(rt.checks[n][1] is False for n in peers) and "event_plane" not in rt.checks
    assert await rt.checks["llm"][0]() == (False, "llm: disabled")
    assert (await rt.checks["peer:safety-service"][0]())[0] is False
    assert (await rt.checks["graph"][0]())[0] is True


@pytest.mark.asyncio
async def test_mvp_160_llm_check_is_the_clients_own_readiness():
    from services.orchestrator_service.src.main import register_orchestrator_readiness
    rt, llm = FakeRuntime(), GatedLLM()
    http = _http(lambda r: httpx.Response(200))
    register_orchestrator_readiness(rt, graph_builder=CompiledStub(), llm_client=llm, http=http, endpoints=ServiceEndpoints())
    assert rt.checks["llm"] == (llm.readiness, False)
    assert await rt.checks["llm"][0]() == (False, "disabled: LLM_PHI_EGRESS_APPROVED is false")


def test_mvp_160_bootstrap_owns_rate_limiting(monkeypatch):
    monkeypatch.setenv("ENVIRONMENT", "development")
    import services.orchestrator_service.src.main as m
    for gone in ("_register_rate_limiting", "_trusted_proxy_hops", "_make_principal_resolver", "_rate_limiting_disabled"):
        assert not hasattr(m, gone)
    [limiter] = [mw for mw in m.create_application().user_middleware if mw.cls.__name__ == "RateLimitMiddleware"]
    # The runtime's limiter: it knows the auth routes and the limit of the chat route.
    assert limiter.kwargs["auth_route_predicate"]("/api/v1/auth/login") is True
    assert limiter.kwargs["limiter"].get_policy("chat-per-user").limit == 30


def test_mvp_160_lifespan_builds_the_graph_from_the_runtime():
    src = MAIN.read_text(encoding="utf-8")
    assert "await OrchestratorGraphBuilder.from_runtime(runtime)" in src
    assert "register_orchestrator_readiness(" in src and "assert_peer_endpoints(SPEC.environment)" in src


# --- the graph check (bug round C-6) ----------------------------------------------------------------------------------


def _served(graph_builder, http):
    """An app of the service runtime with only the orchestrator's own checks."""
    from services.orchestrator_service.src.main import register_orchestrator_readiness
    spec = ServiceRuntimeSpec(service_name="orchestrator-service", environment="development")
    app, runtime = create_service_app(spec, lifespan=None, routers=[], title="t"), ServiceRuntime(spec)
    runtime._attach(app)
    register_orchestrator_readiness(runtime, graph_builder=graph_builder, llm_client=GatedLLM(), http=http,
                                    endpoints=_endpoints())
    return app


def test_mvp_160_ready_is_503_when_the_graph_is_not_usable():
    answer = TestClient(_served(BrokenGraph(), _http(lambda r: httpx.Response(200)))).get("/ready")
    assert answer.status_code == 503
    assert answer.json()["checks"]["graph"] == {"ok": False, "critical": True, "detail": "graph: RuntimeError"}
    assert "secret" not in answer.text


def test_mvp_160_ready_names_a_dead_llm_and_dead_peers_but_stays_200():
    """A crisis message is still screened and paged without them, so the orchestrator must keep its traffic."""
    def refuse(request):
        raise httpx.ConnectError("synthetic")

    answer = TestClient(_served(CompiledStub(), _http(refuse))).get("/ready")
    assert answer.status_code == 200
    checks = answer.json()["checks"]
    assert checks["graph"]["ok"] is True
    assert {name for name, check in checks.items() if not check["ok"]} == {"llm", *PEER_URLS}
    assert checks["peer:safety-service"]["detail"] == "ConnectError"


# --- the peer checks --------------------------------------------------------------------------------------------------


def _peer_checks(http, endpoints=None):
    from services.orchestrator_service.src.main import register_orchestrator_readiness
    rt = FakeRuntime()
    register_orchestrator_readiness(rt, graph_builder=CompiledStub(), llm_client=None, http=http,
                                    endpoints=endpoints or _endpoints())
    return {name: check for name, (check, _) in rt.checks.items() if name.startswith("peer:")}


async def test_mvp_160_every_peer_is_asked_at_its_own_live_route():
    asked = []

    def alive(request):
        asked.append(str(request.url))
        assert request.method == "GET" and "authorization" not in request.headers
        return httpx.Response(200)

    checks = _peer_checks(_http(alive), _endpoints(memory_service_url="http://memory-service:8005/"))
    for name, url in PEER_URLS.items():
        assert await checks[name]() == (True, "ok") and asked.pop() == f"{url}/live" and not asked


async def test_mvp_160_one_dead_peer_does_not_make_the_others_look_dead():
    checks = _peer_checks(_http(lambda r: httpx.Response(503 if r.url.host == "therapy-service" else 200)))
    assert {name for name, check in checks.items() if not (await check())[0]} == {"peer:therapy-service"}


@pytest.mark.parametrize("status", [302, 401, 404, 500, 503])
async def test_mvp_160_a_peer_that_does_not_answer_200_is_not_ok(status):
    checks = _peer_checks(_http(lambda r: httpx.Response(status, headers={"location": "http://elsewhere/live"})))
    assert await checks["peer:safety-service"]() == (False, f"HTTP {status}")


async def test_mvp_160_a_hanging_peer_costs_one_second():
    async def hang(request):
        await asyncio.sleep(30)

    started = time.monotonic()
    ok, detail = await _peer_checks(_http(hang))["peer:memory-service"]()
    assert (ok, detail) == (False, "TimeoutError")
    assert 0.8 < time.monotonic() - started < 5


# --- the lifespan -----------------------------------------------------------------------------------------------------


class _LLM:
    is_available = False
    built = 0

    def __init__(self, settings):
        type(self).built += 1

    async def initialize(self):
        pass

    async def shutdown(self):
        pass

    async def readiness(self):
        return False, "disabled: no provider key"


class _Bridge:
    async def stop(self):
        pass


@pytest.fixture
def composed(monkeypatch):
    """The real lifespan on a real ``ServiceRuntime`` without datastores; what it made, by name."""
    from services.orchestrator_service.src import main
    from services.orchestrator_service.src.agents import chat_agent
    from services.orchestrator_service.src.langgraph import supervisor
    # The lifespan sets these module globals; restore them for the rest of the suite.
    monkeypatch.setattr(chat_agent, "_llm_client", None)
    monkeypatch.setattr(supervisor, "_supervisor_llm_client", None)
    spec = ServiceRuntimeSpec(service_name="orchestrator-service", environment="development")
    seen = SimpleNamespace(main=main, runtime=ServiceRuntime(spec), app=FastAPI())
    monkeypatch.setattr(_LLM, "built", 0)

    @asynccontextmanager
    async def fake_service_runtime(app, spec):
        try:
            yield seen.runtime
        finally:
            await stop_service_runtime(seen.runtime)

    async def bridge(**kwargs):
        return _Bridge()

    monkeypatch.setattr(main, "service_runtime", fake_service_runtime)
    monkeypatch.setattr(main, "initialize_event_bridge", bridge)
    monkeypatch.setattr(main, "UnifiedLLMClient", _LLM)
    monkeypatch.setattr(main, "LLMClientSettings", lambda **kwargs: None)
    return seen


async def test_mvp_160_the_lifespan_registers_the_checks_and_closes_the_probe_client(composed, monkeypatch):
    clients = []

    class Recorded(httpx.AsyncClient):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **{**kwargs, "transport": httpx.MockTransport(lambda r: httpx.Response(200))})
            clients.append(self)

    monkeypatch.setattr(composed.main.httpx, "AsyncClient", Recorded)
    async with composed.main.lifespan(composed.app):
        report = await composed.runtime.evaluate_readiness()
        assert report.ready and set(report.checks) == {"graph", "llm", *PEER_URLS}
        assert report.checks["llm"].detail == "disabled: no provider key"
        assert all(report.checks[peer].ok for peer in PEER_URLS)
        assert composed.app.state.compiled_graph is composed.app.state.graph_builder.get_compiled_graph()
        assert not any(client.is_closed for client in clients)
    assert clients and all(client.is_closed for client in clients)


async def test_mvp_070_a_strict_service_without_a_pool_does_not_start(composed, monkeypatch):
    """Without the table nobody can say whose thread it is."""
    composed.runtime.spec = ServiceRuntimeSpec(service_name="orchestrator-service", environment="production")
    handle = SimpleNamespace(get_compiled_graph=lambda: None, get_checkpointer=lambda: None)

    async def from_runtime(runtime):
        return handle  # it refuses this start as well, for its own reasons

    monkeypatch.setattr(composed.main.OrchestratorGraphBuilder, "from_runtime", from_runtime)
    with pytest.raises(StartupDependencyError) as refused:
        async with composed.main.lifespan(composed.app):
            pytest.fail("the service must not start")
    assert refused.value.component == "thread_registry"


@pytest.mark.parametrize("own,bare", [("staging", "test"), ("production", "production"), ("development", "production")])
async def test_mvp_294_a_strict_start_with_the_replay_buffer_is_refused(composed, monkeypatch, own, bare):
    """WS-11.F6: the lifespan itself asks ``assert_replay_allowed``, before it builds anything."""
    monkeypatch.setattr(composed.main, "assert_peer_endpoints", lambda environment: None)
    monkeypatch.setenv("ENVIRONMENT", bare)
    monkeypatch.setenv("ORCHESTRATOR_ENVIRONMENT", own)
    monkeypatch.setenv("ORCHESTRATOR_ENABLE_WS_REPLAY", "true")
    with pytest.raises(StartupDependencyError) as refused:
        async with composed.main.lifespan(composed.app):
            pytest.fail("the service must not start")
    assert refused.value.component == "ws_replay" and _LLM.built == 0


async def test_mvp_160_the_graph_is_built_after_the_llm_is_configured(composed, monkeypatch):
    """The builder keeps the supervisor's client at build time: built first, it never asks the LLM about a crisis."""
    from services.orchestrator_service.src.langgraph.supervisor import get_supervisor_llm_client
    build, at_build = composed.main.OrchestratorGraphBuilder.from_runtime, []

    async def from_runtime(runtime):
        assert runtime is composed.runtime
        at_build.append(get_supervisor_llm_client())
        return await build(runtime)

    monkeypatch.setattr(composed.main.OrchestratorGraphBuilder, "from_runtime", from_runtime)
    async with composed.main.lifespan(composed.app):
        assert at_build == [composed.app.state.llm_client] and at_build[0] is not None


async def test_mvp_160_a_strict_start_without_peer_urls_is_refused_before_anything_is_built(composed, monkeypatch):
    for name in PEER_URLS:
        monkeypatch.delenv(f"SERVICE_{name.removeprefix('peer:').replace('-', '_').upper()}_URL", raising=False)
    monkeypatch.setenv("ENVIRONMENT", "production")
    with pytest.raises(StartupDependencyError) as refused:
        async with composed.main.lifespan(composed.app):
            pytest.fail("the service must not start")
    assert refused.value.component == "peer_endpoints" and _LLM.built == 0


async def test_mvp_160_a_graph_that_cannot_be_built_stops_the_start(composed, monkeypatch):
    def broken(self):
        raise RuntimeError("synthetic")

    monkeypatch.setattr(composed.main.OrchestratorGraphBuilder, "compile", broken)
    with pytest.raises(RuntimeError, match="synthetic"):
        async with composed.main.lifespan(composed.app):
            pytest.fail("the service must not start")


# --- the stop -----------------------------------------------------------------------------------------------------------


class _Plane:
    """An event plane that needs ``seconds`` for an event, and refuses events once it is stopped."""

    def __init__(self, runtime, seconds=0.0):
        self.events, self.stopped, self.attempts, self.seconds = [], False, 0, seconds
        self.consumers = {}
        runtime.event_plane = self
        runtime.register_shutdown("event_plane", self.stop)

    def subscribe(self, topic, event_types, handler, *, group_id, max_attempts):
        """The consumer runs from here on, so watching it registers a stop of this plane (MVP-071)."""
        self.consumers[f"consumer:{group_id}"] = asyncio.create_task(asyncio.Event().wait())

    def long_running_tasks(self):
        return self.consumers

    async def publish(self, event, *, conn=None):
        self.attempts += 1
        await asyncio.sleep(self.seconds)
        if self.stopped:
            raise RuntimeError("synthetic: the event plane is stopped")
        self.events.append(event)
        return event.metadata.event_id

    async def stop(self):
        self.stopped = True


def _refused_batch(app, answer_in=2.8):
    """What is left of a refused request after its 429: the screen that nobody awaits."""
    messages = [("hello there friend", None), ("I want to kill myself", None)]
    user = "8a3f0d4e-0000-4000-8000-000000000001"
    api._in_background(api._crisis_of_refused(app.state.graph_builder, user, messages, time.monotonic() + answer_in))


@pytest.fixture
def slow_screen(monkeypatch):
    screen = api.screen_local

    def slow(text):
        time.sleep(0.7)
        return screen(text)

    monkeypatch.setattr(api, "screen_local", slow)


async def test_mvp_160_the_stop_waits_for_a_refused_message_that_is_still_screened(composed, slow_screen):
    plane = _Plane(composed.runtime)
    with capture_logs() as logs:
        async with composed.main.lifespan(composed.app):
            _refused_batch(composed.app)
            await asyncio.sleep(0.05)
            assert plane.events == []
    assert plane.stopped and len(plane.events) == 1
    assert not any(e["event"] == "chat_refused_messages_left_at_stop" for e in logs)


async def test_mvp_160_the_stop_waits_for_the_page_that_a_screen_starts_too(composed, slow_screen):
    plane = _Plane(composed.runtime, seconds=1.2)
    async with composed.main.lifespan(composed.app):
        _refused_batch(composed.app, answer_in=0)  # the page outlives the screen
    assert plane.stopped and len(plane.events) == plane.attempts == 1


async def test_mvp_160_the_stop_gives_up_on_a_screen_that_does_not_end_and_says_so(composed, monkeypatch):
    never = asyncio.Event()

    async def hanging(*args, **kwargs):
        await never.wait()

    monkeypatch.setattr(api, "_page_refused", hanging)
    monkeypatch.setattr(composed.main, "REFUSED_SCREENS_STOP_SECONDS", 0.3, raising=False)
    _Plane(composed.runtime)
    started = time.monotonic()
    with capture_logs() as logs:
        async with composed.main.lifespan(composed.app):
            _refused_batch(composed.app)
    never.set()
    assert time.monotonic() - started < 10
    [left] = [e for e in logs if e["event"] == "chat_refused_messages_left_at_stop"]
    assert left["log_level"] == "critical" and left["tasks"] >= 1
