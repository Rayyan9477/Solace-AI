"""MVP-159 / MVP-293 / MVP-356: pooled clients, per-hop timeout, no unsafe retries, correlation headers."""
from __future__ import annotations

import asyncio
import json
from contextlib import asynccontextmanager
from types import SimpleNamespace
from uuid import UUID, uuid4

import httpx
import pytest
from pydantic import ValidationError
from structlog.testing import capture_logs

from services.orchestrator_service.src.agents import (
    assessment_agent,
    chat_agent,
    diagnosis_agent,
    personality_agent,
    therapy_agent,
)
from services.orchestrator_service.src.agents.therapy_agent import (
    TherapyAgent,
    TherapyAgentSettings,
)
from services.orchestrator_service.src.config import get_config
from services.orchestrator_service.src.infrastructure import clients as cl
from services.orchestrator_service.src.langgraph import crisis_screen, memory_node
from services.orchestrator_service.src.langgraph import graph_builder as gb
from services.orchestrator_service.src.langgraph.state_schema import create_initial_state

USER = "8a3f0d4e-0000-4000-8000-000000000001"
TURN = "4b6f1c2a-0000-4000-8000-000000000002"
LONG = "I have been feeling very low and tired for weeks and I do not know why this keeps happening to me"
WORSE = "things are getting worse again since last week"   # a progress update; the chat agent asks the LLM about it
NODES = [
    pytest.param(therapy_agent.therapy_agent_node, id="therapy"),
    pytest.param(diagnosis_agent.diagnosis_agent_node, id="diagnosis"),
    pytest.param(personality_agent.personality_agent_node, id="personality"),
    pytest.param(assessment_agent.assessment_agent_node, id="assessment"),
]


@pytest.fixture(autouse=True)
def headers(monkeypatch):
    async def fake(target, *, on_behalf_of=None):
        return {"Authorization": "Bearer obo", "X-Request-ID": "req-1", "X-Correlation-ID": "corr-1", "X-Turn-ID": TURN}
    for module in (cl, crisis_screen, therapy_agent, diagnosis_agent, personality_agent, assessment_agent, memory_node):
        monkeypatch.setattr(module, "service_auth_headers", fake, raising=False)


def _served(monkeypatch, handler):
    """Every httpx client of the process talks to ``handler``. Returns the requests and the clients made."""
    seen, made, real = [], [], httpx.AsyncClient

    async def record(req):
        seen.append(req)
        answer = handler(req)
        return await answer if asyncio.iscoroutine(answer) else answer

    def make(*args, **kwargs):
        made.append(real(*args, **{**kwargs, "transport": httpx.MockTransport(record)}))
        return made[-1]
    monkeypatch.setattr(httpx, "AsyncClient", make)
    return seen, made


async def _hang(_req):
    await asyncio.sleep(3600)
    return httpx.Response(200, json={})


def _session_started(req):
    """The start of a therapy or diagnosis session, which goes before its first message; None for another request."""
    if req.url.path.endswith(("/sessions/start", "/session/start")):
        return httpx.Response(201, json={"session_id": str(uuid4())})


def _client(handler, timeout=8.0, idem=False):
    return cl.AgentHttpClient(service="therapy-service", base_url="http://therapy-service:8006", timeout_seconds=timeout,
                              transport=httpx.MockTransport(handler), honours_idempotency_key=idem)


def _state(message=LONG, intent="coping_strategy"):
    state = create_initial_state(USER, "s1", message, turn_id=TURN)
    state["intent"] = intent
    return state


def _fell_back(update):
    return update["agent_results"][0]["metadata"].get("fallback_mode") is True


# --- One attempt, unless the provider says that a repeat is safe ---------------------------------------------------

@pytest.mark.asyncio
async def test_mvp_159_therapy_agent_never_reposts_a_failed_message(monkeypatch):
    seen, _ = _served(monkeypatch, lambda req: _session_started(req) or httpx.Response(503))
    state = create_initial_state(USER, "s1", "I need coping strategies")
    state["intent"] = "coping_strategy"
    await TherapyAgent(TherapyAgentSettings(service_url="http://therapy-service:8006")).process(state)
    assert len([p for p in seen if p.url.path.endswith("/message")]) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("node", NODES)
async def test_mvp_159_no_agent_repeats_a_post(monkeypatch, node):
    seen, _ = _served(monkeypatch, lambda req: httpx.Response(503))
    assert _fell_back(await node(_state()))
    # The personality agent asks for the style after a failed detection: two operations, each sent once.
    paths = [r.url.path for r in seen]
    assert len(paths) == len(set(paths)) == (2 if node is personality_agent.personality_agent_node else 1)


@pytest.mark.asyncio
@pytest.mark.parametrize("status", [404, 409, 500, 503])
async def test_mvp_159_post_without_idempotency_support_is_single_shot(status):
    calls = []

    def handler(req):
        calls.append(req)
        return httpx.Response(status, json={})
    resp = await _client(handler).post_json("/api/v1/therapy/sessions/x/message", {"a": 1}, user_id=USER,
                                            idempotency_key=f"{TURN}:therapy:message")
    assert resp.status_code == status and len(calls) == 1
    assert calls[0].headers["Idempotency-Key"] == f"{TURN}:therapy:message"
    assert json.loads(calls[0].content) == {"a": 1}


@pytest.mark.asyncio
async def test_mvp_159_timeout_is_bounded_and_not_retried():
    calls = []

    async def handler(req):
        calls.append(req)
        await asyncio.sleep(1.0)
        return httpx.Response(200, json={})
    with pytest.raises(cl.AgentCallTimeout):
        await _client(handler, timeout=0.2, idem=True).post_json("/x", {}, user_id=USER, idempotency_key="k")
    assert len(calls) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("first", [503, httpx.ConnectError("refused")], ids=["5xx", "transport"])
async def test_mvp_159_honouring_provider_gets_one_retry_on_5xx_and_transport_errors(first):
    calls = []

    def handler(req):
        calls.append(req)
        if len(calls) > 1:
            return httpx.Response(200, json={})
        if isinstance(first, Exception):
            raise first
        return httpx.Response(first)
    assert (await _client(handler, idem=True).post_json("/x", {}, user_id=USER, idempotency_key="k")).status_code == 200
    assert len(calls) == 2


@pytest.mark.asyncio
async def test_mvp_159_an_honouring_provider_gets_no_second_retry_none_on_4xx_and_none_without_a_key():
    for status, key, expected in ((503, "k", 2), (409, "k", 1), (503, None, 1)):
        calls = []

        def handler(req, calls=calls, status=status):
            calls.append(req)
            return httpx.Response(status)
        assert (await _client(handler, idem=True).post_json("/x", {}, user_id=USER, idempotency_key=key)).status_code == status
        assert len(calls) == expected


@pytest.mark.asyncio
async def test_mvp_159_every_post_has_a_key_of_its_own(monkeypatch):
    # The assessment agent asks the diagnosis service only when the diagnosis agent does not run in the same turn.
    seen, _ = _served(monkeypatch, lambda req: _session_started(req) or httpx.Response(503))
    for param in NODES:
        await param.values[0](_state())
    await personality_agent.personality_agent_node(_state("hello"))
    assert [r.headers["Idempotency-Key"] for r in seen] == [
        f"{TURN}:therapy:start", f"{TURN}:therapy:message", f"{TURN}:diagnosis:start",
        f"{TURN}:diagnosis:assess", f"{TURN}:personality:detect", f"{TURN}:personality:style",
        f"{TURN}:diagnosis:start", f"{TURN}:diagnosis:assessment", f"{TURN}:personality:style",
    ]


@pytest.mark.asyncio
async def test_mvp_356_every_hop_carries_correlation_headers():
    seen = []

    def handler(req):
        seen.append(req)
        return httpx.Response(200, json={})
    await _client(handler).post_json("/x", {}, user_id=USER)
    h = seen[0].headers
    assert (h["X-Request-ID"], h["X-Correlation-ID"], h["X-Turn-ID"], h["Authorization"]) == ("req-1", "corr-1", TURN, "Bearer obo")


# --- One pool for each provider ------------------------------------------------------------------------------------

def test_mvp_293_factory_pools_one_client_per_provider():
    f = cl.ServiceClientFactory()
    assert f.agent_client("therapy-service") is f.agent_client("therapy-service")
    assert f.agent_client("therapy-service") is not f.agent_client("diagnosis-service")
    with pytest.raises(ValueError, match="billing-service"):
        f.agent_client("billing-service")


@pytest.mark.asyncio
async def test_mvp_293_two_turns_share_one_client_and_close_all_closes_it(monkeypatch):
    seen, made = _served(monkeypatch, lambda req: httpx.Response(404))
    factory = cl.ServiceClientFactory()
    from services.orchestrator_service.src.agents import configure_agent_runtime
    configure_agent_runtime(clients=factory)
    for _ in range(2):
        await therapy_agent.therapy_agent_node(_state())
    await diagnosis_agent.diagnosis_agent_node(_state())
    await assessment_agent.assessment_agent_node(_state())
    assert len(seen) == 4 and len(made) == 2
    await factory.close_all()
    assert all(client.is_closed for client in made)


@pytest.mark.asyncio
async def test_mvp_293_the_agents_look_their_client_up_on_every_call():
    from services.orchestrator_service.src.agents import configure_agent_runtime
    seen = []
    for name in ("first", "second"):
        def handler(req, name=name):
            seen.append(name)
            return httpx.Response(404)
        configure_agent_runtime(clients=cl.ServiceClientFactory(transport=httpx.MockTransport(handler)))
        for param in NODES:
            await param.values[0](_state())
        await memory_node.memory_retrieval_node(_state())
    assert seen == ["first"] * 6 + ["second"] * 6  # personality: detect and style


@pytest.mark.asyncio
async def test_mvp_293_the_runtime_keeps_the_thread_registry_for_the_agents():
    from services.orchestrator_service.src.agents import configure_agent_runtime
    assert cl.agent_threads() is None
    registry = object()
    configure_agent_runtime(clients=cl.ServiceClientFactory(), threads=registry)
    assert cl.agent_threads() is registry


@pytest.mark.asyncio
async def test_mvp_293_a_pooled_client_keeps_no_cookie_of_a_user():
    seen = []

    def handler(req):
        seen.append(req)
        return httpx.Response(200, json={}, headers={"Set-Cookie": "session=user-1; Path=/"})
    client = _client(handler)
    for _ in range(2):
        await client.post_json("/x", {}, user_id=USER)
    assert len(seen) == 2 and "cookie" not in seen[1].headers


@pytest.mark.asyncio
async def test_mvp_293_an_idle_connection_is_given_up_before_the_provider_closes_it(monkeypatch):
    # uvicorn closes one after 5 s. A POST that meets the close fails, and is not repeated.
    given, real = [], httpx.AsyncClient
    monkeypatch.setattr(httpx, "AsyncClient", lambda *a, **k: given.append(k) or real(*a, **k))
    cl.ServiceClientFactory().agent_client("therapy-service")
    assert given[0]["limits"].keepalive_expiry < 5


@pytest.mark.asyncio
async def test_mvp_020_the_factory_reads_the_peer_urls_when_it_is_made(monkeypatch):
    get_config().endpoints()  # cached with the defaults
    monkeypatch.setenv("SERVICE_THERAPY_SERVICE_URL", "http://gateway:8080/therapy/")
    seen, _ = _served(monkeypatch, lambda req: httpx.Response(404))
    await cl.ServiceClientFactory().agent_client("therapy-service").post_json("/api/v1/x", {}, user_id=USER)
    assert str(seen[0].url) == "http://gateway:8080/therapy/api/v1/x"


def test_mvp_159_the_timeout_of_a_call_is_a_setting_below_the_time_of_a_node(monkeypatch):
    monkeypatch.delenv("ORCHESTRATOR_AGENT_TIMEOUT_SECONDS", raising=False)
    assert cl.AgentTransportSettings().timeout_seconds == 8.0
    monkeypatch.setenv("ORCHESTRATOR_AGENT_TIMEOUT_SECONDS", "3")
    assert cl.AgentTransportSettings().timeout_seconds == 3.0
    for value in ("0", "10.1", "soon"):
        monkeypatch.setenv("ORCHESTRATOR_AGENT_TIMEOUT_SECONDS", value)
        with pytest.raises(ValidationError):
            cl.ServiceClientFactory()


# --- A provider that fails is skipped for a while ------------------------------------------------------------------

def _raising(error):
    def handler(req):
        raise error
    return handler


@pytest.mark.asyncio
@pytest.mark.parametrize("handler,failure", [
    (lambda req: httpx.Response(503), None),
    (_raising(httpx.ConnectError("refused")), httpx.ConnectError),
    (_hang, TimeoutError),
], ids=["5xx", "transport", "timeout"])
async def test_mvp_162_five_failures_open_the_breaker_of_that_provider(handler, failure):
    calls = []

    def counted(req):
        calls.append(req)
        return handler(req)

    async def hanging(req):
        calls.append(req)
        return await handler(req)
    client = _client(hanging if handler is _hang else counted, timeout=0.02)
    for _ in range(5):
        if failure:
            with pytest.raises(failure):
                await client.post_json("/x", {}, user_id=USER)
        else:
            await client.post_json("/x", {}, user_id=USER)
    with pytest.raises(cl.AgentCallUnavailable):
        await client.post_json("/x", {}, user_id=USER)
    assert len(calls) == 5


@pytest.mark.asyncio
async def test_mvp_162_an_answer_below_500_is_no_failure():
    calls, status = [], [503, 503, 503, 503, 404, 503, 503, 503, 503, 403, 200]

    def handler(req):
        calls.append(req)
        return httpx.Response(status[len(calls) - 1])
    client = _client(handler)
    for _ in status:
        await client.post_json("/x", {}, user_id=USER)
    assert len(calls) == len(status)


@pytest.mark.asyncio
async def test_mvp_162_a_call_that_the_turn_cancels_gives_its_probe_back():
    hanging = True

    async def handler(req):
        if hanging:
            await asyncio.sleep(60)
        return httpx.Response(200, json={})
    client = _client(handler)
    client._breaker = breaker = cl.CircuitBreaker(failure_threshold=1, recovery_timeout=0)
    await breaker.record_failure()
    call = asyncio.create_task(client.post_json("/x", {}, user_id=USER))
    await asyncio.sleep(0.05)
    assert breaker.state is cl.CircuitState.HALF_OPEN
    with pytest.raises(cl.AgentCallUnavailable):  # the probe is out
        await client.post_json("/x", {}, user_id=USER)
    call.cancel()
    with pytest.raises(asyncio.CancelledError):
        await call
    assert breaker.state is cl.CircuitState.HALF_OPEN  # the probe has shown nothing, neither way
    hanging = False
    assert (await client.post_json("/x", {}, user_id=USER)).status_code == 200
    assert breaker.state is cl.CircuitState.CLOSED


async def _cancelled(client, calls, by):
    """One call that the provider has and that ends because its caller gives up."""
    before = len(calls)
    if by == "deadline":
        with pytest.raises(TimeoutError) as gave_up:
            async with asyncio.timeout(0.05):
                await client.post_json("/x", {}, user_id=USER)
        assert not isinstance(gave_up.value, cl.AgentCallTimeout), "the client's own limit ended the call"
    else:
        call = asyncio.create_task(client.post_json("/x", {}, user_id=USER))
        await asyncio.sleep(0.05)
        call.cancel()
        with pytest.raises(asyncio.CancelledError):
            await call
    assert len(calls) == before + 1


@pytest.mark.parametrize("by", ["disconnect", "deadline"])
@pytest.mark.parametrize("failures", [0, 4])
def test_mvp_162_a_call_that_its_caller_cancels_is_neither_a_failure_nor_a_success(in_virtual_time, by, failures):
    """Users who leave must not take the provider away from everybody else, nor hide that it is failing."""
    calls, answers = [], [503] * failures

    async def handler(req):
        calls.append(req)
        return httpx.Response(answers.pop(0)) if answers else await _hang(req)

    async def work():
        client = _client(handler)
        for _ in range(failures):
            await client.post_json("/x", {}, user_id=USER)
        for _ in range(client._breaker._failure_threshold + 1):
            await _cancelled(client, calls, by)
        assert client._breaker._failure_count == failures
        assert client._breaker.state is cl.CircuitState.CLOSED
        answers.append(503 if failures else 200)
        assert (await client.post_json("/x", {}, user_id=USER)).status_code == (503 if failures else 200)
        assert client._breaker.state is (cl.CircuitState.OPEN if failures else cl.CircuitState.CLOSED)
    in_virtual_time(work)


@pytest.mark.parametrize("node", [*NODES, pytest.param(memory_node.memory_retrieval_node, id="memory")])
def test_mvp_162_turns_that_are_cancelled_do_not_open_the_breaker(monkeypatch, in_virtual_time, node):
    seen, _ = _served(monkeypatch, _hang)

    async def work():
        for _ in range(6):
            turn = asyncio.create_task(node(_state()))
            await asyncio.sleep(0.05)
            turn.cancel()
            with pytest.raises(asyncio.CancelledError):
                await turn
        (client,) = cl._runtime.clients._clients.values()
        assert client._breaker._failure_count == 0 and client._breaker.state is cl.CircuitState.CLOSED
    in_virtual_time(work)
    assert len(seen) == 6


@pytest.mark.asyncio
async def test_mvp_162_a_token_that_cannot_be_made_is_not_the_providers_failure(monkeypatch):
    async def no_token(target, *, on_behalf_of=None):
        raise RuntimeError("service auth is not initialized")
    monkeypatch.setattr(cl, "service_auth_headers", no_token)
    client = _client(lambda req: httpx.Response(200))
    for _ in range(6):
        with pytest.raises(RuntimeError, match="not initialized"):
            await client.post_json("/x", {}, user_id=USER)


# --- Time: a hop, a node, the turn ---------------------------------------------------------------------------------

@pytest.mark.parametrize("node", NODES)
def test_mvp_159_a_hung_provider_costs_an_agent_one_hop(monkeypatch, in_virtual_time, node):
    seen, _ = _served(monkeypatch, _hang)
    update, seconds = in_virtual_time(lambda: node(_state()))
    # A hung detection takes its hop; the style request of the personality agent gets what is left of the node's time.
    hops, ends = (2, 9.9) if node is personality_agent.personality_agent_node else (1, 8.0)
    assert _fell_back(update) and len(seen) == hops
    assert seconds == pytest.approx(ends, abs=0.1)


def test_mvp_159_the_hops_of_one_node_share_ten_seconds(in_virtual_time):
    calls = []

    async def slow(req):
        calls.append(req)
        await asyncio.sleep(7)
        return httpx.Response(200, json={})

    async def node():
        client = _client(slow)
        async with cl.agent_node_budget():
            await client.post_json("/start", {}, user_id=USER)
            with pytest.raises(cl.AgentCallTimeout):
                await client.post_json("/message", {}, user_id=USER)
            with pytest.raises(cl.AgentCallTimeout):
                await client.post_json("/message", {}, user_id=USER)
        return client
    client, seconds = in_virtual_time(node)
    assert 9.5 < seconds <= 10.0
    assert len(calls) == 2, "a hop without time must not be sent"
    assert client._breaker._failure_count == 1, "a hop that was not sent is not the provider's failure"


def test_mvp_159_a_node_ends_after_ten_seconds_whatever_it_does(in_virtual_time):
    async def node():
        with pytest.raises(TimeoutError):
            async with cl.agent_node_budget():
                await asyncio.sleep(60)
        return await _client(lambda req: httpx.Response(200)).post_json("/x", {}, user_id=USER)
    answer, seconds = in_virtual_time(node)
    assert seconds == pytest.approx(10.0) and answer.status_code == 200  # the limit ends with the node


@pytest.mark.parametrize("node,client,method", [
    (therapy_agent.therapy_agent_node, therapy_agent.TherapyServiceClient, "start_session"),
    (diagnosis_agent.diagnosis_agent_node, diagnosis_agent.DiagnosisServiceClient, "start_session"),
    (personality_agent.personality_agent_node, personality_agent.PersonalityServiceClient, "detect_personality"),
    (assessment_agent.assessment_agent_node, diagnosis_agent.DiagnosisServiceClient, "start_session"),
], ids=["therapy", "diagnosis", "personality", "assessment"])
def test_mvp_159_every_agent_node_has_the_limit(monkeypatch, in_virtual_time, node, client, method):
    async def many_hops(*args, **kwargs):
        await asyncio.sleep(3600)
    monkeypatch.setattr(client, method, many_hops)
    update, seconds = in_virtual_time(lambda: node(_state()))
    assert _fell_back(update) and seconds == pytest.approx(10.0)


class _HungLLM:
    is_available = True

    def __init__(self):
        self.asked = 0

    async def generate(self, **kwargs):
        self.asked += 1
        await asyncio.sleep(3600)


def _turn(monkeypatch, in_virtual_time, message, *, supervisor_llm=None, chat_llm=None, safety_client=None, checkpointing=False):
    """One turn on the real graph with the real time limits, and the seconds that it took."""
    monkeypatch.setattr(gb, "get_supervisor_llm_client", lambda: supervisor_llm)
    monkeypatch.setattr(chat_agent, "_llm_client", chat_llm)
    monkeypatch.setattr(chat_agent, "_cached_chat_agent", None)
    builder = gb.OrchestratorGraphBuilder(gb.GraphBuilderSettings(enable_checkpointing=checkpointing), safety_client=safety_client)
    builder.compile()
    return in_virtual_time(lambda: builder.run_turn(
        user_id=USER, thread_id=str(uuid4()), session_id="s1", message=message, turn_id=UUID(TURN), channel="rest"))


@pytest.mark.parametrize("message,shown", [
    ("I've been getting better since last week", "chat"), (WORSE, "emotion"),
])
def test_mvp_165_a_progress_update_with_a_hung_therapy_service_gets_the_other_replies(
        monkeypatch, in_virtual_time, calm_screen, message, shown):
    def handler(req):
        if req.url.path.startswith("/api/v1/therapy"):
            return _session_started(req) or _hang(req)
        return httpx.Response(503)
    seen, _ = _served(monkeypatch, handler)
    result, seconds = _turn(monkeypatch, in_virtual_time, message)
    assert any(r.url.path.startswith("/api/v1/therapy") and r.url.path.endswith("/message") for r in seen), "therapy was not asked"
    assert gb.TURN_TIMEOUT not in result.degraded and result.response_text != gb.SAFE_FALLBACK_TEXT
    assert shown in result.agents and "therapy" not in result.agents
    assert seconds < 12


def test_mvp_165_the_limits_of_all_steps_together_fit_into_the_turn(monkeypatch, in_virtual_time, calm_screen):
    # Whatever is asked hangs: the safety service (2 s), memory (3 s), the supervisor's LLM (4 s), then side by side the
    # chat agent's LLM (10 s) and an agent that uses its whole node limit (10 s).
    async def restarts(*args, **kwargs):
        await asyncio.sleep(3600)
    monkeypatch.setattr(therapy_agent.TherapyServiceClient, "start_session", restarts)
    seen, _ = _served(monkeypatch, _hang)
    supervisor_llm, chat_llm = _HungLLM(), _HungLLM()
    safety = crisis_screen.SafetyCheckClient(
        "http://safety-service:8002", timeout_seconds=gb.TurnSettings().safety_check_timeout_seconds)
    result, seconds = _turn(monkeypatch, in_virtual_time, WORSE, supervisor_llm=supervisor_llm, chat_llm=chat_llm, safety_client=safety,
                            checkpointing=True)
    assert {"/api/v1/safety/check", "/api/v1/memory/context"} <= {r.url.path for r in seen}
    assert supervisor_llm.asked == chat_llm.asked == 1
    assert gb.TURN_TIMEOUT not in result.degraded and gb.GRAPH_ERROR not in result.degraded
    assert {"safety_service_timeout", "memory_unavailable", "llm_unavailable"} <= set(result.degraded)
    assert "emotion" in result.agents and result.response_text
    assert 18.5 < seconds <= gb.TurnSettings().turn_timeout_seconds - 0.5


# --- A setting that is wrong costs the agent, not the turn ----------------------------------------------------------

@pytest.mark.asyncio
@pytest.mark.parametrize("node,variable,field", [
    (therapy_agent.therapy_agent_node, "ORCHESTRATOR_THERAPY_AGENT_ENABLE_HOMEWORK", "enable_homework"),
    (diagnosis_agent.diagnosis_agent_node, "ORCHESTRATOR_DIAGNOSIS_AGENT_ENABLE_DIFFERENTIAL", "enable_differential"),
    (personality_agent.personality_agent_node, "ORCHESTRATOR_PERSONALITY_AGENT_ENABLE_STYLE_ADAPTATION", "enable_style_adaptation"),
    (assessment_agent.assessment_agent_node, "ORCHESTRATOR_DIAGNOSIS_AGENT_ENABLE_DIFFERENTIAL", None),
], ids=["therapy", "diagnosis", "personality", "assessment"])
@pytest.mark.parametrize("value", ["hunter2", "false"], ids=["invalid", "valid"])
async def test_mvp_159_an_agent_node_never_fails_the_graph(monkeypatch, node, variable, field, value):
    seen, _ = _served(monkeypatch, lambda req: _session_started(req) or httpx.Response(503, json={"detail": "swordfish"}))
    monkeypatch.setenv(variable, value)
    with capture_logs() as logs:
        update = await node(_state())
    assert _fell_back(update)
    assert "hunter2" not in f"{update}{logs}" and "swordfish" not in f"{update}{logs}"
    if value == "hunter2" and field:
        [failure] = [e for e in logs if e.get("invalid_settings")]
        assert failure["invalid_settings"] == [field] and failure["log_level"] == "error"


@pytest.mark.asyncio
@pytest.mark.parametrize("node", NODES)
async def test_mvp_159_the_log_names_the_kind_of_a_failure_and_never_its_text(monkeypatch, node):
    refused = _raising(httpx.ConnectError(f"hunter2 {LONG}"))
    _served(monkeypatch, lambda req: _session_started(req) or refused(req))
    with capture_logs() as logs:
        assert _fell_back(await node(_state()))
    calls = [e for e in logs if e["event"] == "agent_call_failed"]
    # The personality agent asks for the style even when its detection failed: two calls, two lines.
    assert len(calls) == (2 if node is personality_agent.personality_agent_node else 1)
    assert all(call["error_type"] == "ConnectError" and call["service"].endswith("-service") for call in calls)
    assert "hunter2" not in f"{logs}"


@pytest.mark.asyncio
@pytest.mark.parametrize("node", NODES)
async def test_mvp_159_a_cancelled_turn_still_cancels_the_agent(monkeypatch, node):
    _served(monkeypatch, _hang)
    with pytest.raises(TimeoutError):
        await asyncio.wait_for(node(_state()), 0.1)


# --- The service wires it ------------------------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_mvp_293_the_service_gives_the_agents_one_factory_and_closes_it_after_the_graph(monkeypatch, calm_screen):
    from fastapi import FastAPI

    from services.orchestrator_service.src import main
    from services.orchestrator_service.src.langgraph import supervisor

    closers, checks = [], []

    async def nothing(*args, **kwargs):
        return None

    async def bridge(**kwargs):
        return SimpleNamespace(stop=nothing)

    @asynccontextmanager
    async def runtime(app, spec):
        yield SimpleNamespace(spec=spec, pg_pool=object(), redis=None, event_plane=None, phi_codec=None,
                              register_shutdown=lambda name, closer: closers.append((name, closer)),
                              register_readiness_check=lambda name, check, critical=True: checks.append(name))

    llm = SimpleNamespace(initialize=nothing, shutdown=nothing, readiness=nothing, is_available=False)
    monkeypatch.setattr(chat_agent, "_llm_client", None)
    monkeypatch.setattr(chat_agent, "_cached_chat_agent", None)
    monkeypatch.setattr(supervisor, "_supervisor_llm_client", None)
    monkeypatch.setattr(main, "service_runtime", runtime)
    monkeypatch.setattr(main, "initialize_event_bridge", bridge)
    monkeypatch.setattr(main, "UnifiedLLMClient", lambda settings: llm)
    app = FastAPI()
    async with main.lifespan(app):
        client = cl.agent_client("therapy-service")
        assert cl.agent_threads() is app.state.thread_registry
        names = [name for name, _ in closers]
        # Closers run last-registered first.
        assert names.index("agent_clients") < names.index("safety_check_client")
        await dict(closers)["agent_clients"]()
        assert client._http.is_closed
