"""MVP-021: every agent and memory call carries an obo service token for the user."""
from __future__ import annotations
import asyncio
import json
import time
from uuid import UUID
import httpx
import jwt
import pytest
from pydantic import SecretStr, ValidationError
from solace_clinical import ScreenResult
from solace_common.enums import CrisisLevel
from solace_security import service_auth
from solace_security.auth import AuthSettings
from solace_security.service_auth import ServiceAuthSettings, ServiceTokenManager
from structlog.testing import capture_logs
from services.orchestrator_service.src.agents import assessment_agent, diagnosis_agent, personality_agent, therapy_agent
from services.orchestrator_service.src.events import session_uuid
from services.orchestrator_service.src.infrastructure import clients
from services.orchestrator_service.src.infrastructure.clients import MemoryServiceClient
from services.orchestrator_service.src.langgraph import crisis_screen, graph_builder, memory_node
from services.orchestrator_service.src.langgraph.state_schema import AgentResult, AgentType, create_initial_state

USER = "8a3f0d4e-0000-4000-8000-000000000001"
OTHER_USER = "8a3f0d4e-0000-4000-8000-000000000002"
SESSION = "5c1d2e3f-0000-4000-8000-000000000004"
PROVIDER_SESSION = "7d2b9c1e-0000-4000-8000-000000000003"
THERAPY_START = "/api/v1/therapy/sessions/start"
DIAGNOSIS_START = "/api/v1/diagnosis/session/start"
# The start of a session, then the message in it.
SESSION_PATHS = {
    "therapy-service": [THERAPY_START, f"/api/v1/therapy/sessions/{PROVIDER_SESSION}/message"],
    "diagnosis-service": [DIAGNOSIS_START, "/api/v1/diagnosis/assess"],
}
LONG = "I have been feeling very low and tired for weeks and I do not know why this keeps happening to me"
KEY = "synthetic-test-key-of-48-characters-0123456789ab"
_HTTPX_CLIENT = httpx.AsyncClient

def _therapy():
    return therapy_agent.TherapyAgent(therapy_agent.TherapyAgentSettings(service_url="http://therapy-service:8006")).process


def _diagnosis():
    return diagnosis_agent.DiagnosisAgent(diagnosis_agent.DiagnosisAgentSettings(service_url="http://diagnosis-service:8004")).process


def _personality():
    return personality_agent.PersonalityAgent(
        personality_agent.PersonalityAgentSettings(service_url="http://personality-service:8007")).process


def _assessment():
    return assessment_agent.assessment_agent_node


def _memory(**settings):
    return memory_node.MemoryRetrievalNode(memory_node.MemoryNodeSettings(enable_retrieval=True, **settings)).process


CALLERS = [
    pytest.param(_therapy, "therapy-service", id="therapy"),
    pytest.param(_diagnosis, "diagnosis-service", id="diagnosis"),
    pytest.param(_personality, "personality-service", id="personality"),
    pytest.param(_assessment, "diagnosis-service", id="assessment"),
    pytest.param(_memory, "memory-service", id="memory"),
]


def _state(user=USER, session=SESSION, message=LONG):
    state = create_initial_state(user, session, message)
    state["intent"] = "emotional_support"
    return state


def _served(monkeypatch, handler):
    """Every httpx client of the process talks to ``handler``."""
    monkeypatch.setattr(httpx, "AsyncClient",
                        lambda *a, **k: _HTTPX_CLIENT(*a, **{**k, "transport": httpx.MockTransport(handler)}))


def _refuse(req, status):
    """Every request is refused, except the start of a provider session: without one, the user's message is never sent."""
    if req.url.path in (THERAPY_START, DIAGNOSIS_START):
        return httpx.Response(201, json={"session_id": PROVIDER_SESSION})
    return httpx.Response(status, json={"detail": "refused"})


@pytest.fixture
def requests(monkeypatch):
    """The requests made; each is refused with 403, which no caller of these tests waits to repeat."""
    seen = []

    def handler(req):
        seen.append(req)
        return _refuse(req, 403)
    _served(monkeypatch, handler)
    return seen


@pytest.fixture
def wire(monkeypatch):
    seen, calls = [], []

    def handler(req):
        seen.append(req)
        return _refuse(req, 503)
    _served(monkeypatch, handler)

    async def fake(target, *, on_behalf_of=None):
        calls.append((target, on_behalf_of))
        return {"Authorization": f"Bearer obo-{target}"}
    monkeypatch.setattr(clients, "service_auth_headers", fake)
    return seen, calls


@pytest.fixture
def real_tokens(monkeypatch):
    """The service identity that the runtime gives the orchestrator, with a synthetic key."""
    monkeypatch.setattr(service_auth, "_service_token_manager", ServiceTokenManager(
        AuthSettings(secret_key=SecretStr(KEY)), ServiceAuthSettings(service_name="orchestrator-service")))


@pytest.fixture
def no_identity(monkeypatch):
    monkeypatch.setattr(service_auth, "_service_token_manager", None)


def _claims(request):
    token = request.headers["Authorization"].removeprefix("Bearer ")
    return jwt.decode(token, KEY, algorithms=["HS256"], audience="solace-ai-api", issuer="solace-ai")


def _assert_the_message_was_sent(target, requests):
    """Therapy and diagnosis ask twice. A test that sees only the start says nothing about the request with the user's text."""
    if target in SESSION_PATHS:
        assert [r.url.path for r in requests] == SESSION_PATHS[target]


def _fell_back(update):
    [result] = update["agent_results"]
    return result["metadata"].get("fallback_mode") is True


@pytest.mark.asyncio
@pytest.mark.parametrize("caller,target", CALLERS)
async def test_mvp_021_calls_carry_an_obo_token(wire, caller, target):
    seen, calls = wire
    await caller()(_state())
    assert seen, "no request was made"
    assert all(r.headers.get("Authorization") == f"Bearer obo-{target}" for r in seen)
    assert set(calls) == {(target, USER)}
    _assert_the_message_was_sent(target, seen)


@pytest.mark.asyncio
async def test_mvp_021_memory_maps_a_client_session_id(wire):
    seen, _ = wire
    await _memory()(create_initial_state(USER, "chat-2026-10-18", "hello"))
    assert seen, "a non-UUID session id must be mapped, not dropped"
    assert json.loads(seen[0].content)["session_id"] == str(session_uuid("chat-2026-10-18"))


@pytest.mark.asyncio
async def test_mvp_021_the_style_request_of_a_short_message_carries_the_token(wire):
    seen, calls = wire
    await _personality()(_state(message="hello"))
    assert [r.url.path for r in seen] == ["/api/v1/personality/style"]
    assert seen[0].headers.get("Authorization") == "Bearer obo-personality-service"
    assert calls == [("personality-service", USER)]


@pytest.mark.asyncio
async def test_mvp_021_calls_without_a_user_use_a_plain_service_token(wire):
    seen, calls = wire
    client = therapy_agent.TherapyServiceClient()
    with pytest.raises(httpx.HTTPStatusError):
        await client.get_techniques()
    assert calls == [("therapy-service", None)]
    assert seen[0].headers.get("Authorization") == "Bearer obo-therapy-service"


@pytest.mark.asyncio
async def test_mvp_021_symptom_extraction_acts_for_the_user_it_is_given(wire):
    seen, calls = wire
    client = diagnosis_agent.DiagnosisServiceClient()
    with pytest.raises(httpx.HTTPStatusError):
        await client.extract_symptoms("hello", [], user_id=USER)
    assert calls == [("diagnosis-service", USER)]
    assert seen[0].headers.get("Authorization") == "Bearer obo-diagnosis-service"


@pytest.mark.asyncio
@pytest.mark.parametrize("message", [LONG, "hello"], ids=["long", "short"])  # short: personality asks for the style only
@pytest.mark.parametrize("caller,target", CALLERS)
async def test_mvp_021_one_caller_never_reuses_a_token_for_another_user(real_tokens, requests, caller, target, message):
    run = caller()
    for user in (USER, OTHER_USER):
        requests.clear()
        await run(_state(user=user, message=message))
        assert requests, "no request was made"
        _assert_the_message_was_sent(target, requests)
        claims = [_claims(r) for r in requests]
        assert {c["metadata"]["obo_sub"] for c in claims} == {user}
        assert {c["sub"] for c in claims} == {"service:orchestrator-service"}
        assert {json.loads(r.content)["user_id"] for r in requests} == {user}


@pytest.mark.asyncio
async def test_mvp_021_symptom_extraction_never_reuses_a_token(real_tokens, requests):
    client = diagnosis_agent.DiagnosisServiceClient()
    for user in (USER, OTHER_USER, None):
        with pytest.raises(httpx.HTTPStatusError):
            await client.extract_symptoms("hello", [], user_id=user)
    assert [_claims(r)["metadata"].get("obo_sub") for r in requests] == [USER, OTHER_USER, None]


@pytest.mark.asyncio
@pytest.mark.parametrize("caller,target", CALLERS)
async def test_mvp_021_a_user_without_a_uuid_gets_the_fallback_and_no_request(real_tokens, requests, caller, target):
    assert _fell_back(await caller()(_state(user="user-1")))
    assert requests == []


@pytest.mark.asyncio
@pytest.mark.parametrize("caller,target", CALLERS)
async def test_mvp_021_without_a_service_identity_nothing_is_sent(no_identity, requests, caller, target):
    assert _fell_back(await caller()(_state()))
    assert requests == []


@pytest.mark.asyncio
@pytest.mark.parametrize("caller,target", CALLERS)
@pytest.mark.parametrize("raw", ["chat-2026-10-18", "../../../../internal?x="])
async def test_mvp_021_every_provider_gets_the_same_session_uuid(real_tokens, requests, caller, target, raw):
    # The providers accept UUIDs only: a client's text must not reach them. Therapy and diagnosis have session ids of their own
    # (WS-11.9, 11.10), so they get neither the client's id nor its UUID as the session. Therapy gets the UUID in a field of its own,
    # with each message, because memory has the turns of the chat under it (WS-15.F5).
    await caller()(_state(session=raw))
    assert requests, "no request was made"
    _assert_the_message_was_sent(target, requests)
    for request in requests:
        assert request.url.path.startswith("/api/v1/")
        if target in SESSION_PATHS:
            body = json.loads(request.content)
            starts = request.url.path == SESSION_PATHS[target][0]
            assert body.get("session_id") == (None if starts else PROVIDER_SESSION)
            assert body.pop("chat_session_id", None) == (
                str(session_uuid(raw)) if target == "therapy-service" and not starts else None)
            assert raw not in request.content.decode() and str(session_uuid(raw)) not in json.dumps(body)
        elif request.url.path == "/api/v1/personality/style":  # the provider's style request names no session
            assert set(json.loads(request.content)) == {"user_id"}
        else:
            assert json.loads(request.content)["session_id"] == str(session_uuid(raw))


@pytest.mark.asyncio
async def test_mvp_021_assemble_context_sends_the_headers_it_is_given(wire, monkeypatch):
    seen, _ = wire
    client = MemoryServiceClient()
    client._config.max_retries = 0
    args = {"user_id": session_uuid("u"), "session_id": session_uuid("s"), "current_message": "hello"}
    await client.assemble_context(**args, headers={"Authorization": "Bearer given"})
    await client.assemble_context(**args)
    assert [r.headers.get("Authorization") for r in seen] == ["Bearer given", None]


# WS-10.7 hand-off: memory runs before the LLM classifier, so a slow memory service must not use up the turn.

@pytest.mark.asyncio
async def test_mvp_162_a_memory_service_that_hangs_costs_at_most_the_limit(wire, monkeypatch):
    async def hang(_req):
        await asyncio.sleep(30)
        return httpx.Response(200, json={})
    _served(monkeypatch, hang)
    started = time.perf_counter()
    update = await asyncio.wait_for(_memory(timeout_seconds=1.0)(_state()), 10)
    assert time.perf_counter() - started < 2.5
    assert _fell_back(update) and update["assembled_context"] == ""


@pytest.mark.asyncio
async def test_mvp_162_a_refused_retrieval_is_not_repeated(wire):
    seen, _ = wire
    started = time.perf_counter()
    assert _fell_back(await asyncio.wait_for(_memory(timeout_seconds=1.5)(_state()), 20))
    assert time.perf_counter() - started < 3.0
    assert len(seen) == 1, "the memory service does not read an idempotency key (IF-11)"


def test_mvp_162_the_limit_is_a_small_part_of_the_turn():
    assert memory_node.MemoryNodeSettings().timeout_seconds == 3.0
    with pytest.raises(ValidationError):
        memory_node.MemoryNodeSettings(timeout_seconds=10.5)


@pytest.mark.asyncio
async def test_mvp_162_the_limit_is_an_error_of_the_retrieval(wire, monkeypatch):
    async def hang(_req):
        await asyncio.sleep(30)
        return httpx.Response(200, json={})
    _served(monkeypatch, hang)
    node = memory_node.MemoryRetrievalNode(memory_node.MemoryNodeSettings(timeout_seconds=1.0))
    with pytest.raises(TimeoutError, match="Memory service"):
        await asyncio.wait_for(node._retrieve_context(USER, SESSION, LONG), 10)


# The memory node runs before the LLM is asked about a crisis: whatever is wrong with it, the graph must go on.

@pytest.fixture
def fresh_memory_node(monkeypatch):
    monkeypatch.setattr(memory_node, "_shared_memory_node", None)


def _no_settings():
    raise RuntimeError("no memory node: hunter2")


_BROKEN_MEMORY = [
    pytest.param({"TIMEOUT_SECONDS": "15"}, id="limit_above_the_range"),
    pytest.param({"TIMEOUT_SECONDS": "soon"}, id="limit_is_no_number"),
    pytest.param({"TOKEN_BUDGET": "0"}, id="budget_below_the_range"),
    pytest.param({"ENABLE_RETRIEVAL": "perhaps"}, id="switch_is_no_boolean"),
    pytest.param({"FALLBACK_ON_ERROR": "false"}, id="refused_with_the_old_switch_off"),
    pytest.param({}, id="no_node"),
]


def _break_memory(monkeypatch, env):
    for name, value in env.items():
        monkeypatch.setenv(f"ORCHESTRATOR_MEMORY_NODE_{name}", value)
    if not env:
        monkeypatch.setattr(memory_node, "MemoryNodeSettings", _no_settings)


@pytest.mark.asyncio
@pytest.mark.parametrize("env", _BROKEN_MEMORY)
async def test_mvp_162_a_broken_memory_node_does_not_keep_the_llm_from_seeing_a_crisis(
        fresh_memory_node, real_tokens, requests, monkeypatch, env):
    _break_memory(monkeypatch, env)
    asked, pages = [], []

    class Llm:
        is_available = True

        async def generate(self, **kwargs):
            asked.append(kwargs)
            return json.dumps({"intent": "crisis_disclosure", "confidence": 0.9, "category": "suicidal_ideation"})

    class Plane:
        async def publish(self, event, *, conn=None):
            pages.append(event)
            return event.metadata.event_id

    class Safety:
        async def check(self, **_kwargs):
            return crisis_screen.failed_check("error")

    async def chat(_state):
        return {"agent_results": [AgentResult(agent_type=AgentType.CHAT, success=True, response_content="Tell me more.",
                                              confidence=0.7).to_dict()]}
    nothing = ScreenResult(level=CrisisLevel.NONE, categories=frozenset(), rule_ids=(), negated_rule_ids=(), lexicon_version="test")
    for module in (crisis_screen, graph_builder):
        monkeypatch.setattr(module, "screen_local", lambda _text: nothing, raising=False)
    monkeypatch.setattr(graph_builder, "get_supervisor_llm_client", Llm)
    monkeypatch.setattr(graph_builder, "_import_agent_nodes", lambda: dict.fromkeys(
        ("chat", "diagnosis", "therapy", "personality", "assessment", "emotion"), chat))
    crisis_screen.warm_up()
    builder = graph_builder.OrchestratorGraphBuilder(event_plane=Plane(), safety_client=Safety())
    for turn in (1, 2):
        result = await builder.run_turn(user_id=USER, thread_id=f"t-{turn}", session_id="s1", message="only the LLM knows this one",
                                        turn_id=UUID(int=turn), channel="rest")
        assert len(asked) == turn, "the LLM was not asked"
        assert result.crisis is not None and result.crisis.level == "HIGH"
        assert len(pages) == turn
        assert graph_builder.GRAPH_ERROR not in result.degraded


@pytest.mark.asyncio
@pytest.mark.parametrize("env", _BROKEN_MEMORY)
async def test_mvp_162_a_broken_memory_node_gives_the_empty_context(fresh_memory_node, real_tokens, requests, monkeypatch, env):
    _break_memory(monkeypatch, env)
    with capture_logs() as logs:
        update = await memory_node.memory_retrieval_node(_state())
    assert _fell_back(update) and update["assembled_context"] == "" and update["memory_context"]["fallback_mode"] is True
    event = "memory_retrieval_error" if "FALLBACK_ON_ERROR" in env else "memory_node_failed"
    [failure] = [entry for entry in logs if entry["event"] == event]
    assert failure["log_level"] == "error"
    if env and "FALLBACK_ON_ERROR" not in env:
        [name] = env
        assert failure["invalid_settings"] == [name.lower()]
    assert "hunter2" not in f"{failure}{update}"


@pytest.mark.asyncio
async def test_mvp_162_a_cancelled_turn_still_cancels_the_memory_node(fresh_memory_node, wire, monkeypatch):
    async def hang(_req):
        await asyncio.sleep(30)
        return httpx.Response(200, json={})
    _served(monkeypatch, hang)
    with pytest.raises(TimeoutError):
        await asyncio.wait_for(memory_node.memory_retrieval_node(_state()), 0.3)
