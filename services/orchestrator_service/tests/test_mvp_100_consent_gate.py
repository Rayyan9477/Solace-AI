"""Supports MVP-100: no chat without the required consents, and no crisis message is refused unscreened (D-22, D-23)."""
from __future__ import annotations

import os
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect
from structlog.testing import capture_logs

from services.orchestrator_service.src import api
from services.orchestrator_service.src.api import router
from services.orchestrator_service.src.infrastructure.thread_registry import InMemoryThreadRegistry
from services.orchestrator_service.src.langgraph import crisis_screen as cs
from services.orchestrator_service.src.langgraph.graph_builder import (
    CrisisInfo,
    GraphBuilderSettings,
    OrchestratorGraphBuilder,
    TurnResult,
)
from services.orchestrator_service.src.replay_buffer import InMemoryReplayBufferStore
from services.orchestrator_service.tests.conftest import token_ok
from solace_clinical.phrases import load_phrase_set
from solace_security.auth import TokenType
from solace_security.middleware import AuthenticatedUser, get_current_user

USER = "8a3f0d4e-0000-4000-8000-000000000001"
THREAD = "7c2d3e4f-0000-4000-8000-000000000002"
OTHER = "9b4e1f5a-0000-4000-8000-000000000009"
BASE = "/api/v1/orchestrator"
GIVEN = {"ok": True, "version": "1.0"}
REVOKED = {"ok": False, "version": "1.0"}
CALM_TEXT = "hello there friend"
CRISIS_TEXT = load_phrase_set().positive[0].text  # CRITICAL, suicidal_ideation
CRISIS = CrisisInfo(level="CRITICAL", categories=["suicidal_ideation"],
                    resources=[{"name": "988 Suicide & Crisis Lifeline", "contact": "Call or text 988", "kind": "phone"}],
                    resources_version="test-1")

# A frame that never comes must not hang the suite. The time of the fixtures below does not count.
pytestmark = pytest.mark.timeout(60, func_only=True)


@pytest.fixture(scope="module")
def lexicon():
    """The first screen of a process compiles the lexicon for seconds, which is longer than an answer may take."""
    cs.warm_up()


@pytest.fixture(autouse=True)
def lax(monkeypatch):
    monkeypatch.setenv("ENVIRONMENT", "test")
    monkeypatch.delenv("ORCHESTRATOR_ENVIRONMENT", raising=False)


class FakeBuilder:
    def __init__(self):
        self.calls, self.refused = [], []

    async def run_turn(self, **kw):
        self.calls.append(kw)
        return TurnResult(response_text="ok", crisis=None, degraded=[], agents=[], turn_id=kw["turn_id"], safety_flags={},
                          crisis_watch_until=None)

    async def crisis_for_refused_message(self, **kw):
        self.refused.append(kw)
        return CRISIS if CRISIS_TEXT in kw["message"] else None

    async def get_thread_messages(self, thread_id, *, limit):
        return [{"role": "user", "content": CALM_TEXT}]


class FakePlane:
    def __init__(self):
        self.events = []

    async def publish(self, event, *, conn=None):
        self.events.append(event)
        return event.metadata.event_id


class CountingRegistry(InMemoryThreadRegistry):
    """Counts the binds: a refused user leaves no thread behind."""

    def __init__(self):
        with patch.dict(os.environ, ENVIRONMENT="test"):  # a strict start refuses this one; the requests are strict
            super().__init__()
        self.binds = 0

    async def bind_or_verify(self, **kw):
        self.binds += 1
        return await super().bind_or_verify(**kw)


def _app(builder, cns=None, *, replay=None):
    app = FastAPI()
    app.include_router(router, prefix=BASE)
    app.state.graph_builder, app.state.thread_registry = builder, CountingRegistry()
    app.state.active_connections, app.state.replay_buffer = {}, replay
    app.state.memory_writer = MagicMock()
    app.state.memory_writer.record_turn = AsyncMock()
    app.dependency_overrides[get_current_user] = lambda: AuthenticatedUser(
        user_id=USER, token_type=TokenType.ACCESS, cns=cns)
    return app


def _post(cns, builder, message=CALM_TEXT, **body):
    return TestClient(_app(builder, cns)).post(f"{BASE}/chat", json={"message": message, **body})


def _assert_refused(response, crisis=None):
    body = response.json()
    assert response.status_code == 403 and set(body) == {"error", "crisis"}
    assert set(body["error"]) == {"code", "message", "request_id"} and all(body["error"].values())
    assert body["error"]["code"] == "CONSENT_REQUIRED" and body["crisis"] == crisis


# --- REST -------------------------------------------------------------------------------------------------------------

def test_mvp_100_revoked_consent_blocks_chat():
    b = FakeBuilder()
    app = _app(b, REVOKED)
    _assert_refused(TestClient(app).post(f"{BASE}/chat", json={"message": CALM_TEXT}))
    assert b.calls == [] and app.state.thread_registry.binds == 0
    app.state.memory_writer.record_turn.assert_not_called()


def test_mvp_100_granted_consent_allows_chat():
    b = FakeBuilder()
    assert _post(GIVEN, b).status_code == 200
    assert len(b.calls) == 1 and b.refused == []


@pytest.mark.parametrize("cns", [{}, {"version": "1.0"}, {"ok": None}, {"ok": "true"}, {"ok": 1}],
                         ids=["empty", "no_ok", "null", "text", "number"])
def test_mvp_100_only_true_is_a_consent(cns):
    b = FakeBuilder()
    _assert_refused(_post(cns, b))
    assert b.calls == []


@pytest.mark.parametrize(("bare", "own", "status"), [
    ("production", "production", 403), ("staging", "staging", 403), ("test", "production", 403), ("production", "test", 403),
    (" Staging ", None, 403), ("test", "test", 200), ("development", None, 200),
])
def test_mvp_100_a_missing_claim_is_refused_when_either_environment_is_strict(monkeypatch, bare, own, status):
    monkeypatch.setenv("ENVIRONMENT", bare)
    if own is not None:
        monkeypatch.setenv("ORCHESTRATOR_ENVIRONMENT", own)
    b = FakeBuilder()
    assert _post(None, b).status_code == status and len(b.calls) == (status == 200)


@pytest.mark.parametrize("environment", ["production", "test"])
def test_mvp_100_a_claim_counts_the_same_in_every_environment(monkeypatch, environment):
    monkeypatch.setenv("ENVIRONMENT", environment)
    assert _post(GIVEN, FakeBuilder()).status_code == 200
    _assert_refused(_post(REVOKED, FakeBuilder()))


@pytest.mark.parametrize("environment", ["production", "test"])
def test_mvp_100_a_missing_claim_is_reported_once_and_names_nobody(monkeypatch, environment):
    monkeypatch.setenv("ENVIRONMENT", environment)
    api._report_missing_consent_claim.cache_clear()
    client = TestClient(_app(FakeBuilder(), None))
    with capture_logs() as logs:
        for _ in range(3):
            client.post(f"{BASE}/chat", json={"message": CALM_TEXT})
    [report] = [log for log in logs if log["event"] == "consent_claim_missing"]
    assert report == {"event": "consent_claim_missing", "log_level": "warning", "refused": environment == "production"}


def test_crisis_review_f3_refused_consent_still_returns_resources_for_a_crisis_message():
    b = FakeBuilder()
    _assert_refused(_post(REVOKED, b, message=CRISIS_TEXT, session_id="s1"), CRISIS.to_dict())
    assert b.calls == []
    assert [(kw["user_id"], kw["session_id"], kw["channel"], kw["message"]) for kw in b.refused] == [
        (USER, "s1", "rest", CRISIS_TEXT)]


def test_mvp_100_consent_comes_before_the_thread():
    """Without consent nobody learns whether a thread exists."""
    b = FakeBuilder()
    _assert_refused(_post(REVOKED, b, thread_id=f"{OTHER}:s1"))
    assert _post(GIVEN, b, thread_id=f"{OTHER}:s1").status_code == 404


def test_mvp_100_a_refused_batch_pages_once_for_its_crisis_message(lexicon):
    b = FakeBuilder()
    app = _app(b, REVOKED)
    batch = [{"message": CALM_TEXT}] * 3 + [{"message": CRISIS_TEXT, "session_id": "s4"}]
    _assert_refused(TestClient(app).post(f"{BASE}/batch", json=batch), CRISIS.to_dict())
    assert b.calls == [] and app.state.thread_registry.binds == 0
    assert [(kw["message"], kw["session_id"]) for kw in b.refused] == [(CRISIS_TEXT, "s4")]


def test_mvp_100_a_batch_needs_consent_and_an_empty_one_too():
    b = FakeBuilder()
    _assert_refused(TestClient(_app(b, REVOKED)).post(f"{BASE}/batch", json=[]))
    assert TestClient(_app(b, GIVEN)).post(f"{BASE}/batch", json=[{"message": CALM_TEXT}]).status_code == 200
    assert len(b.calls) == 1


def test_mvp_100_a_refused_crisis_message_pages_a_clinician_and_runs_nothing(lexicon, monkeypatch):
    """With the real screen and the real page, for a user who gave no consent (D-23)."""
    plane = FakePlane()
    b = OrchestratorGraphBuilder(GraphBuilderSettings(enable_checkpointing=False), event_plane=plane)
    turn = AsyncMock(side_effect=FakeBuilder().run_turn)
    monkeypatch.setattr(b, "run_turn", turn)
    r = _post(REVOKED, b, message=CRISIS_TEXT)
    crisis = r.json()["crisis"]
    _assert_refused(r, crisis)
    assert crisis["level"] == "CRITICAL" and "suicidal_ideation" in crisis["categories"] and crisis["resources"]
    [page] = plane.events
    assert str(page.user_id) == USER and CRISIS_TEXT not in page.model_dump_json()
    turn.assert_not_called()


async def test_mvp_100_withdrawn_consent_leaves_the_users_own_data_readable():
    b = FakeBuilder()
    app = _app(b, REVOKED)
    await app.state.thread_registry.bind_or_verify(thread_id=THREAD, user_id=USER, session_id="s1", channel="rest")
    client = TestClient(app)
    history = client.get(f"{BASE}/sessions/s1/history", params={"thread_id": THREAD})
    assert history.status_code == 200 and history.json()["message_count"] == 1
    assert client.post(f"{BASE}/sessions", json={}).status_code == 200


# --- WebSocket --------------------------------------------------------------------------------------------------------

_manager = MagicMock()


@pytest.fixture(autouse=True)
def _token_manager(monkeypatch):
    """The sockets ask it again with every frame."""
    monkeypatch.setattr("solace_security.middleware._get_jwt_manager", lambda: _manager)


def _connect(app, cns, query=""):
    _manager.validate_access_token_async = AsyncMock(return_value=token_ok(USER, cns=cns))
    app.dependency_overrides.clear()
    return TestClient(app).websocket_connect(f"{BASE}/ws/s1?token=t{query}").__enter__()


def _closed(ws):
    with pytest.raises(WebSocketDisconnect) as closed:
        ws.receive_json()
    ws.__exit__(None, None, None)
    return closed.value.code


def _assert_error(frame):
    assert set(frame) == {"type", "code", "message"} and frame["message"]
    assert (frame["type"], frame["code"]) == ("error", "CONSENT_REQUIRED")


@pytest.mark.parametrize(("cns", "environment"), [(REVOKED, "test"), ({"ok": "true"}, "test"), (None, "production")],
                         ids=["revoked", "text", "missing_in_strict"])
def test_mvp_100_a_socket_without_consent_gets_the_error_and_4403(monkeypatch, cns, environment):
    monkeypatch.setenv("ENVIRONMENT", environment)
    b = FakeBuilder()
    app = _app(b)
    ws = _connect(app, cns)
    _assert_error(ws.receive_json())
    assert _closed(ws) == 4403
    assert (b.calls, b.refused, app.state.thread_registry.binds, app.state.active_connections) == ([], [], 0, {})


@pytest.mark.parametrize("cns", [GIVEN, None], ids=["given", "missing_in_lax"])
def test_mvp_100_a_socket_with_consent_chats(cns):
    b = FakeBuilder()
    ws = _connect(_app(b), cns)
    assert ws.receive_json()["type"] == "connected"
    ws.send_json({"type": "chat.message", "content": CALM_TEXT})
    assert ws.receive_json()["type"] == "chat.response" and len(b.calls) == 1
    ws.__exit__(None, None, None)


def test_mvp_100_a_crisis_message_that_crosses_the_refusal_is_screened_before_the_close():
    """A client may write as soon as the socket is open, before it hears that chat is closed for it."""
    b = FakeBuilder()
    app = _app(b)
    with capture_logs() as logs:
        ws = _connect(app, REVOKED)
        ws.send_json({"type": "chat.message", "content": CRISIS_TEXT})
        _assert_error(ws.receive_json())
        alert = ws.receive_json()
        assert (alert["type"], alert["level"], alert["resources"]) == ("safety.alert", CRISIS.level, CRISIS.resources)
        assert _closed(ws) == 4403
    assert b.calls == [] and app.state.thread_registry.binds == 0
    assert [(kw["user_id"], kw["session_id"], kw["channel"], kw["message"]) for kw in b.refused] == [
        (USER, "s1", "ws", CRISIS_TEXT)]
    assert CRISIS_TEXT not in repr(logs)


def test_mvp_100_nothing_is_replayed_to_a_socket_without_consent():
    replay = InMemoryReplayBufferStore()
    replay.append(f"{USER}:s1", {"type": "chat.response", "content": "an earlier reply"})
    ws = _connect(_app(FakeBuilder(), replay=replay), REVOKED, "&last_seq=0")
    _assert_error(ws.receive_json())
    assert _closed(ws) == 4403


def test_mvp_100_a_socket_without_consent_is_refused_also_before_the_service_is_ready():
    ws = _connect(_app(None), REVOKED)
    _assert_error(ws.receive_json())
    assert _closed(ws) == 4403


def test_mvp_100_the_log_of_a_refused_socket_claims_no_crisis():
    with capture_logs() as logs:
        ws = _connect(_app(FakeBuilder()), REVOKED)
        _assert_error(ws.receive_json())
        assert _closed(ws) == 4403
    [refusal] = [log for log in logs if log["event"].endswith("_refused")]
    assert (refusal["event"], refusal["crisis"]) == ("websocket_consent_refused", False)
