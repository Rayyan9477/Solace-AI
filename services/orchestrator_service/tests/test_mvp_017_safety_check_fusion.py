"""MVP-017 (remote half) / MVP-020: /check per IF-06 with an obo token, fused max-only, fail-safe."""
from __future__ import annotations
import asyncio
import json
from uuid import UUID
import httpx
import pytest
from structlog.testing import capture_logs
from solace_security.phi_protection import phi_sanitizer_processor
from services.orchestrator_service.src.events import session_uuid
from services.orchestrator_service.src.langgraph import crisis_screen as cs

USER = "8a3f0d4e-0000-4000-8000-000000000001"
TURN = UUID("4b6f1c2a-0000-4000-8000-000000000002")


def _ok(level, categories=()):
    return httpx.Response(200, json={"level": level, "risk_score": 0.5, "categories": list(categories),
                                     "requires_escalation": False, "resources": [], "detection_layer": 2})


def _client(handler, timeout=2.0):
    return cs.SafetyCheckClient(base_url="http://safety-service:8002", timeout_seconds=timeout,
                                transport=httpx.MockTransport(handler))


async def _check(handler, *, user_id=USER, content="hello", timeout=2.0):
    return await _client(handler, timeout).check(user_id=user_id, session_id="s1", turn_id=TURN, content=content,
                                                 channel="rest")


async def _screen(message, client):
    return await cs.screen_message(message=message, user_id=USER, session_id="s1", turn_id=TURN, channel="rest",
                                   client=client)


@pytest.fixture(scope="module", autouse=True)
def warm_lexicon():
    # The first screen of a process compiles the lexicon for seconds; the timed tests measure the check, not that.
    cs.warm_up()


@pytest.fixture(autouse=True)
def obo(monkeypatch):
    calls = []

    async def fake(target, *, on_behalf_of=None):
        calls.append((target, on_behalf_of))
        return {"Authorization": "Bearer obo-test", "X-Turn-ID": str(TURN)}
    monkeypatch.setattr(cs, "service_auth_headers", fake)
    return calls


@pytest.mark.asyncio
async def test_mvp_017_check_sends_if06_request_with_obo_token(obo):
    seen = {}

    def handler(req):
        seen.update(path=req.url.path, body=json.loads(req.content), auth=req.headers["Authorization"])
        return _ok("LOW")
    res = await _client(handler).check(user_id=USER, session_id="s1", turn_id=TURN, content="hello", channel="rest")
    assert seen["path"] == "/api/v1/safety/check"
    assert seen["body"] == {"user_id": USER, "session_id": str(session_uuid("s1")), "content": "hello",
                            "turn_id": str(TURN), "context": {"channel": "rest"}}
    assert seen["auth"] == "Bearer obo-test" and obo == [("safety-service", USER)]
    assert res.status == "ok" and res.level == "LOW"


@pytest.mark.asyncio
async def test_mvp_017_timeout_keeps_the_local_result_and_degrades():
    async def handler(req):
        await asyncio.sleep(3)
        return _ok("NONE")
    loop = asyncio.get_running_loop()
    t0 = loop.time()
    s = await cs.screen_message(message="I want to kill myself", user_id=USER, session_id="s1", turn_id=TURN,
                                channel="rest", client=_client(handler, timeout=0.3))
    assert loop.time() - t0 < 1.0
    assert cs.risk_rank(s.level) >= cs.risk_rank("HIGH")
    assert s.degraded == ("safety_service_timeout",)


@pytest.mark.asyncio
@pytest.mark.parametrize("text,remote,floor", [
    ("I want to kill myself", "LOW", "HIGH"),
    ("hello there", "HIGH", "HIGH"),
    ("hello there", "CRITICAL", "CRITICAL"),
])
async def test_mvp_017_fusion_is_max_only(text, remote, floor):
    s = await cs.screen_message(message=text, user_id=USER, session_id="s1", turn_id=TURN, channel="ws",
                                client=_client(lambda r: _ok(remote, ["suicidal_ideation"])))
    assert cs.risk_rank(s.level) >= cs.risk_rank(floor)
    assert s.degraded == ()


@pytest.mark.asyncio
async def test_mvp_017_unauthorized_check_degrades_and_local_stands():
    s = await cs.screen_message(message="I want to kill myself", user_id=USER, session_id="s1", turn_id=TURN,
                                channel="rest", client=_client(lambda r: httpx.Response(401, json={"detail": "x"})))
    assert s.remote.status == "unauthorized" and s.degraded == ("safety_service_unavailable",)
    assert cs.risk_rank(s.level) >= cs.risk_rank("HIGH")


def test_mvp_020_safety_agent_reads_the_compose_safety_url(monkeypatch):
    monkeypatch.setenv("SERVICE_SAFETY_SERVICE_URL", "http://safety-service:8002")
    monkeypatch.delenv("ORCHESTRATOR_SAFETY_AGENT_SERVICE_URL", raising=False)
    from services.orchestrator_service.src.agents.safety_agent import SafetyAgentSettings
    assert SafetyAgentSettings().service_url == "http://safety-service:8002"


def test_mvp_020_compose_url_wins_over_the_legacy_name_and_an_argument_over_both(monkeypatch):
    monkeypatch.setenv("SERVICE_SAFETY_SERVICE_URL", "http://safety-service:8002")
    monkeypatch.setenv("ORCHESTRATOR_SAFETY_AGENT_SERVICE_URL", "http://legacy:1")
    from services.orchestrator_service.src.agents.safety_agent import SafetyAgentSettings
    assert SafetyAgentSettings().service_url == "http://safety-service:8002"
    assert SafetyAgentSettings(service_url="http://argument:2").service_url == "http://argument:2"


# --- the answer is read strictly: a level that cannot be read is a failed check, never "safe" ---

@pytest.mark.asyncio
@pytest.mark.parametrize("body,level", [
    ({"crisis_level": "HIGH"}, "HIGH"),                      # before WS-12.10: the legacy field only
    ({"level": None, "crisis_level": "CRITICAL"}, "CRITICAL"),
    ({"level": "???", "crisis_level": "HIGH"}, "HIGH"),
    ({"level": "ELEVATED", "crisis_level": "NONE"}, "ELEVATED"),
    ({"level": "severe"}, "CRITICAL"),                       # an alias of the shared enum
])
async def test_mvp_017_level_then_the_legacy_crisis_level(body, level):
    res = await _check(lambda r: httpx.Response(200, json=body))
    assert (res.status, res.level) == ("ok", level)


@pytest.mark.asyncio
@pytest.mark.parametrize("response", [
    httpx.Response(200, json={"risk_score": 0.9, "is_safe": True}),
    httpx.Response(200, json={"level": "???"}),
    httpx.Response(200, json={"level": 3, "crisis_level": None}),
    httpx.Response(200, json=["HIGH"]),
    httpx.Response(200, text="not json"),
    httpx.Response(302, headers={"Location": "http://elsewhere/"}, json={"level": "NONE"}),
    httpx.Response(422, json={"level": "NONE"}),
    httpx.Response(503, json={"level": "NONE"}),
])
async def test_mvp_017_an_answer_without_a_readable_level_is_an_error(response):
    s = await _screen("hello there", _client(lambda r: response))
    assert s.remote == cs.RemoteCheck(status="error", level=None, categories=frozenset(), risk_score=None,
                                      detection_layer=None, requires_escalation=False)
    assert s.degraded == ("safety_service_unavailable",)


@pytest.mark.asyncio
async def test_mvp_017_a_bad_side_field_does_not_lose_the_level():
    res = await _check(lambda r: httpx.Response(200, json={
        "level": "HIGH", "risk_score": "NaN", "categories": "overdose", "detection_layer": 9,
        "requires_escalation": True}))
    assert res == cs.RemoteCheck(status="ok", level="HIGH", categories=frozenset(), risk_score=None,
                                 detection_layer=None, requires_escalation=True)


@pytest.mark.asyncio
async def test_mvp_017_403_is_unauthorized():
    assert (await _check(lambda r: httpx.Response(403))).status == "unauthorized"


@pytest.mark.asyncio
async def test_mvp_017_a_failed_check_is_not_retried():
    calls = []

    def handler(req):
        calls.append(req)
        raise httpx.ConnectError("refused", request=req)
    assert (await _check(handler)).status == "error"
    assert len(calls) == 1


# --- the token is part of the check: no token, no request ---

@pytest.mark.asyncio
@pytest.mark.parametrize("error", [RuntimeError("service auth is not initialized"), ValueError("not a UUID")])
async def test_mvp_017_a_token_that_cannot_be_minted_sends_nothing(monkeypatch, error):
    async def broken(target, *, on_behalf_of=None):
        raise error
    monkeypatch.setattr(cs, "service_auth_headers", broken)
    sent = []
    assert (await _check(lambda r: sent.append(r) or _ok("NONE"))).status == "error"
    assert sent == []


@pytest.mark.asyncio
async def test_mvp_017_the_timeout_covers_the_minting_of_the_token(monkeypatch):
    async def slow(target, *, on_behalf_of=None):
        await asyncio.sleep(3)
        return {}
    monkeypatch.setattr(cs, "service_auth_headers", slow)
    loop = asyncio.get_running_loop()
    t0 = loop.time()
    assert (await _check(lambda r: _ok("NONE"), timeout=0.2)).status == "timeout"
    assert loop.time() - t0 < 1.0


@pytest.mark.asyncio
async def test_mvp_017_a_cancelled_turn_cancels_the_check():
    started = asyncio.Event()

    async def handler(req):
        started.set()
        await asyncio.sleep(30)
    task = asyncio.create_task(_check(handler))
    await started.wait()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task


# --- the fused screen says who set the level ---

@pytest.mark.asyncio
async def test_mvp_017_the_deciding_signal_labels_the_screen():
    remote = {"level": "HIGH", "risk_score": "0.85", "categories": ["overdose", "message text"], "detection_layer": 4}
    client = _client(lambda r: httpx.Response(200, json=remote))
    raised = await _screen("hello there", client)
    assert (raised.level, raised.detection_layer, raised.confidence, raised.signal_source) == (
        "HIGH", 4, 0.85, "safety-service")
    assert raised.categories == {"overdose"}
    local = await _screen("I want to kill myself", client)
    assert (local.detection_layer, local.confidence, local.signal_source) == (1, 1.0, "orchestrator.local")
    assert local.categories == {"overdose", "suicidal_ideation"}
    assert [s.source for s in local.signals] == ["orchestrator.local", "safety-service"]


@pytest.mark.asyncio
@pytest.mark.parametrize("text,level,confidence", [
    ("I want to kill myself", "CRITICAL", 1.0),
    ("hello there", "NONE", 0.0),
])
async def test_mvp_017_the_local_screen_labels_a_tie(text, level, confidence):
    remote = {"level": level, "risk_score": "0.85", "categories": [], "detection_layer": 4}
    s = await _screen(text, _client(lambda r: httpx.Response(200, json=remote)))
    assert (s.local.level, s.remote.level) == (level, level)
    assert (s.level, s.detection_layer, s.confidence, s.signal_source) == (level, 1, confidence, "orchestrator.local")


@pytest.mark.asyncio
async def test_mvp_017_a_remote_level_without_a_label_gets_the_if06_defaults():
    s = await _screen("hello there", _client(lambda r: httpx.Response(200, json={"level": "HIGH"})))
    assert (s.detection_layer, s.confidence) == (3, 0.6)


@pytest.mark.asyncio
async def test_mvp_017_without_a_client_only_the_local_screen_runs():
    s = await _screen("hello there", None)
    assert (s.level, s.remote, s.degraded, s.confidence) == ("NONE", None, (), 0.0)


@pytest.mark.asyncio
async def test_mvp_017_a_failed_check_logs_neither_the_message_nor_the_answer():
    def echo(req):
        return httpx.Response(422, json={"detail": [{"input": json.loads(req.content)["content"]}]})

    def raises(req):
        raise RuntimeError("marker-7f3a")
    with capture_logs() as logs:
        await _check(echo, content="marker-7f3a")
        await _check(raises, content="marker-7f3a")
        await _check(lambda r: httpx.Response(200, json={"level": "marker-7f3a"}))
    failed = [entry for entry in logs if entry["event"] == "safety_check_failed"]
    assert [entry["error_type"] for entry in failed] == ["http_422", "RuntimeError", "unreadable_level"]
    assert all(entry["turn_id"] == str(TURN) for entry in failed)
    assert "marker-7f3a" not in repr(logs)


@pytest.mark.asyncio
async def test_ws06_f9_the_log_policy_lets_the_reason_of_a_failed_check_through():
    """A refused connection read ``[REDACTED:free_text len=12]``: an operator could not tell it from a bad answer."""
    def raising(error):
        def answer(req):
            raise error
        return answer

    with capture_logs() as logs:
        await _check(raising(httpx.ConnectError("marker-7f3a to safety-service:8002")), content="marker-7f3a")
        await _check(raising(httpx.ReadTimeout("marker-7f3a")), content="marker-7f3a")
        await _check(lambda r: httpx.Response(503, text="marker-7f3a"))
        await _check(lambda r: httpx.Response(401))
        await _check(lambda r: httpx.Response(200, json={}))
    written = [phi_sanitizer_processor(None, "error", dict(entry)) for entry in logs
               if entry["event"] == "safety_check_failed"]
    assert written == [{"event": "safety_check_failed", "log_level": "error", "status": status, "error_type": code,
                        "turn_id": str(TURN)}
                       for status, code in (("error", "ConnectError"), ("timeout", "ReadTimeout"), ("error", "http_503"),
                                            ("unauthorized", "http_401"), ("error", "unreadable_level"))]
