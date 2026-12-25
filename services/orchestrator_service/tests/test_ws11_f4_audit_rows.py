"""WS-11.F4: a read of a chat history, a chat turn, a replay and a refusal leave a row in the audit trail (IF-14).

The rows pass through the real ``AuditWriter``; only the write to PostgreSQL is replaced, by ``Store``. No crisis lexicon
is loaded. The rows on a real PostgreSQL are in ``tests/realinfra/orchestrator-edge-contracts``.
"""
from __future__ import annotations

import asyncio
import hashlib
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock
from uuid import uuid4

import httpx
import pytest
import structlog
from fastapi import HTTPException
from structlog.testing import capture_logs

from services.orchestrator_service.src import api, main
from services.orchestrator_service.src.infrastructure.thread_registry import InMemoryThreadRegistry
from services.orchestrator_service.src.replay_buffer import InMemoryReplayBufferStore
from services.orchestrator_service.src.websocket import WsLimiter
from services.orchestrator_service.tests.conftest import token_ok
from services.orchestrator_service.tests.ws_wire import (
    BASE,
    CALM_TEXT,
    CRISIS,
    CRISIS_TEXT,
    OTHER,
    USER,
    FakeBuilder,
    Wire,
    accepted,
    chat,
    kinds,
    make_app,
    refused,
    stub_screen,
)
from solace_infrastructure.runtime import ServiceRuntimeSpec
from solace_infrastructure.runtime import http as runtime_http
from solace_infrastructure.runtime.metrics import AUDIT_WRITE_FAILURES
from solace_security import audit_runtime
from solace_security.auth import TokenType
from solace_security.middleware import AuthenticatedUser, get_current_user

SESSION = "5e550000-0000-4000-8000-000000000001"
OWN, THEIRS = "11111111-0000-4000-8000-000000000001", "22222222-0000-4000-8000-000000000002"
OWN_SOCKET, THEIR_SOCKET = f"{USER}:{SESSION}", f"{OTHER}:{SESSION}"
SECRET = "zzsynthetic private words"
CHAT, BATCH = f"{BASE}/chat", f"{BASE}/batch"
HISTORY = f"{BASE}/sessions/{SESSION}/history"
HISTORY_ROUTE = f"{BASE}/sessions/{{session_id}}/history"
WS_ROUTE = f"{BASE}/ws/{{session_id}}"

pytestmark = pytest.mark.timeout(60, func_only=True)


class Store:
    """
    Keeps the rows that the writer is asked to add. ``hung``: it never answers. ``fails``: it refuses each one.
    ``seconds``: how long it takes for one, two at a time like the real one. ``written``: those that it has added.
    """

    def __init__(self):
        self.records, self.written, self.hung, self.fails, self.seconds = [], [], False, False, 0.0
        self.on_append = lambda: None
        self._slots = asyncio.Semaphore(audit_runtime._MAX_WRITES_PER_PROCESS)

    async def append(self, record):
        if self.seconds:
            async with self._slots:
                await asyncio.sleep(self.seconds)
        self.records.append(record)
        self.on_append()
        if self.hung:
            await asyncio.Event().wait()
        if self.fails:
            raise ConnectionError(SECRET)
        self.written.append(record)
        return len(self.records)

    async def rows(self):
        """The rows, once every write has ended."""
        while running := {*getattr(api, "_audit_rows", ()), *audit_runtime._running}:
            await asyncio.wait(running)
        return [SimpleNamespace(**{**record, "details": json.loads(record["details"])}) for record in self.records]

    async def row(self):
        rows = await self.rows()
        assert len(rows) == 1, [vars(row) for row in rows]
        return rows[0]


@pytest.fixture(autouse=True)
def store(monkeypatch):
    kept = Store()
    keyring = audit_runtime.AuditKeyring.from_keys("synthetic-" * 4)
    writer = audit_runtime.AuditWriter("orchestrator-service", object(), keyring)
    writer._append = kept.append
    monkeypatch.setattr(audit_runtime, "_runtime",
                        audit_runtime._AuditRuntime(object(), keyring, writer, strict=False))
    monkeypatch.setattr(api, "screen_local", stub_screen)
    return kept


@pytest.fixture(autouse=True)
def jwt(monkeypatch):
    """What the JWT manager says about a socket's token; a list gives one answer after the other."""
    manager = SimpleNamespace(validate_access_token_async=AsyncMock(return_value=accepted()))
    monkeypatch.setattr("solace_security.middleware._get_jwt_manager", lambda: manager)
    return manager.validate_access_token_async


class Builder(FakeBuilder):
    """
    Also has a history. ``fail``: the turn or the read raises. ``slow``: the messages whose turn never ends. A turn takes
    ``seconds``.
    """

    def __init__(self, fail=False, slow=(), degraded=(), seconds=0.0):
        super().__init__()
        self.fail, self.slow, self.degraded, self.seconds = fail, slow, list(degraded), seconds

    async def run_turn(self, **kw):
        if self.fail:
            raise RuntimeError(SECRET)
        result = await super().run_turn(**kw)
        await asyncio.sleep(3600 if kw["message"] in self.slow else self.seconds)
        result.degraded.extend(self.degraded)
        return result

    async def get_thread_messages(self, thread_id, *, limit):
        if self.fail:
            raise RuntimeError(SECRET)
        return [{"role": "user", "content": SECRET}, {"role": "assistant", "content": SECRET}]


class DownRegistry(InMemoryThreadRegistry):
    async def bind_or_verify(self, **ids):
        raise ConnectionError(SECRET)

    async def get_binding(self, thread_id, user_id):
        raise ConnectionError(SECRET)


@pytest.fixture
def virtual_time(in_virtual_time, monkeypatch):
    """``in_virtual_time``, without the threads of anyio for sync dependencies: its clock would not wait for them."""
    async def at_once(work, *args, **kwargs):
        return work(*args, **kwargs)
    monkeypatch.setattr("fastapi.dependencies.utils.run_in_threadpool", at_once)
    return in_virtual_time


async def _registry():
    registry = InMemoryThreadRegistry()
    for thread_id, user_id in ((OWN, USER), (OWN_SOCKET, USER), (THEIRS, OTHER), (THEIR_SOCKET, OTHER)):
        await registry.bind_or_verify(thread_id=thread_id, user_id=user_id, session_id=SESSION, channel="rest")
    return registry


async def _app(builder=None, registry=None, user=None):
    app = make_app(builder or Builder(), registry or await _registry())
    principal = user or AuthenticatedUser(user_id=USER, token_type=TokenType.ACCESS)
    app.dependency_overrides[get_current_user] = lambda: principal
    runtime_http.install_exception_handlers(
        app, ServiceRuntimeSpec(service_name="orchestrator-service", environment="test", edge=True))
    return app


def _client(app):
    return httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://edge", timeout=60)


async def _post(app, path, body):
    async with _client(app) as client:
        return await client.post(path, json=body)


async def _read(app, thread_id, **query):
    async with _client(app) as client:
        return await client.get(HISTORY, params={"thread_id": thread_id, **query})


def _user(**fields):
    return AuthenticatedUser(user_id=USER, token_type=TokenType.ACCESS, **fields)


NO_CONSENT = {"ok": False}


# --- the history (ORCH-1) -------------------------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_a_read_of_the_history_leaves_a_row(store):
    assert (await _read(await _app(), OWN)).status_code == 200
    row = await store.row()
    assert (row.event_type, row.outcome, row.action) == ("phi_read", "success", f"GET {HISTORY_ROUTE}")
    assert (row.actor_id, row.actor_type, row.subject_user_id) == (USER, "user", USER)
    assert (row.resource_type, row.resource_id) == ("chat_history", OWN)
    assert row.details == {"method": "GET", "route": HISTORY_ROUTE, "status_code": 200, "count": 2}


@pytest.mark.asyncio
async def test_each_read_of_the_history_has_its_own_row(store):
    app = await _app()
    for _ in range(2):
        await _read(app, OWN)
    assert [row.resource_id for row in await store.rows()] == [OWN, OWN]


@pytest.mark.asyncio
@pytest.mark.parametrize("thread_id", [THEIRS, THEIR_SOCKET, str(uuid4())], ids=["bound", "by its name", "unknown"])
async def test_the_history_of_a_foreign_thread_leaves_a_denied_row_without_a_patient(store, thread_id):
    assert (await _read(await _app(), thread_id)).status_code == 404
    row = await store.row()
    assert (row.event_type, row.outcome, row.actor_id, row.subject_user_id) == ("phi_read", "denied", USER, None)
    assert row.resource_id == thread_id  # what the caller asked for
    assert row.details == {"method": "GET", "route": HISTORY_ROUTE, "status_code": 404, "reason_code": "THREAD_NOT_FOUND"}


@pytest.mark.asyncio
async def test_a_history_whose_owner_is_not_known_names_no_patient(store):
    assert (await _read(await _app(registry=DownRegistry()), OWN)).status_code == 503
    row = await store.row()
    assert (row.outcome, row.subject_user_id, row.resource_id) == ("failure", None, OWN)
    assert (row.details["status_code"], row.details["reason_code"]) == (503, "HISTORY_UNAVAILABLE")


@pytest.mark.asyncio
async def test_a_history_that_cannot_be_read_names_the_patient(store):
    assert (await _read(await _app(Builder(fail=True)), OWN)).status_code == 503
    row = await store.row()
    assert (row.outcome, row.subject_user_id, row.resource_id) == ("failure", USER, OWN)


@pytest.mark.asyncio
async def test_a_history_request_that_does_not_reach_the_handler_leaves_a_row_too(store):
    app = await _app()
    assert (await _read(app, OWN, limit=0)).status_code == 422
    del app.state.graph_builder
    assert (await _read(app, OWN)).status_code == 503
    rows = await store.rows()
    assert [(row.outcome, row.details["status_code"], row.subject_user_id, row.resource_id) for row in rows] == [
        ("failure", 422, None, None), ("failure", 503, None, None)]


@pytest.mark.asyncio
@pytest.mark.parametrize("thread_id, subject, more", [(OWN, USER, {}), (THEIRS, None, {"on_behalf_of": USER})],
                         ids=["own", "foreign"])
async def test_a_service_that_reads_for_the_user_is_the_actor(store, thread_id, subject, more):
    user = AuthenticatedUser(user_id=USER, token_type=TokenType.SERVICE, via_service="memory-service")
    await _read(await _app(user=user), thread_id)
    row = await store.row()
    assert (row.actor_id, row.actor_type, row.subject_user_id) == ("memory-service", "service", subject)
    assert row.details["via_service"] == "memory-service"
    assert {key: row.details[key] for key in row.details if key == "on_behalf_of"} == more


@pytest.mark.asyncio
async def test_a_user_token_cannot_put_a_service_in_its_place(store):
    await _read(await _app(user=_user(metadata={"via_service": "memory-service"})), OWN)
    row = await store.row()
    assert (row.actor_id, row.actor_type) == (USER, "user") and "via_service" not in row.details


# --- a turn over REST (ORCH-3) --------------------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_a_chat_turn_leaves_a_row(store):
    answer = await _post(await _app(), CHAT, {"message": SECRET, "thread_id": OWN, "session_id": SECRET})
    assert answer.status_code == 200
    row = await store.row()
    assert (row.event_type, row.outcome, row.action) == ("phi_write", "success", f"POST {CHAT}")
    assert (row.actor_id, row.subject_user_id) == (USER, USER)
    assert (row.resource_type, row.resource_id) == ("chat_turn", OWN)
    assert row.details == {"method": "POST", "route": CHAT, "status_code": 200}


@pytest.mark.asyncio
async def test_the_row_of_a_turn_on_a_new_thread_names_that_thread(store):
    answer = await _post(await _app(), CHAT, {"message": CALM_TEXT})
    assert (await store.row()).resource_id == answer.json()["thread_id"]


@pytest.mark.asyncio
async def test_the_row_of_a_turn_says_what_did_not_work(store):
    answer = await _post(await _app(Builder(degraded=["llm_unavailable"]), DownRegistry()), CHAT,
                         {"message": CALM_TEXT, "thread_id": OWN})
    row = await store.row()
    assert row.outcome == "success" and row.details["reason_code"] == "thread_registry_unavailable,llm_unavailable"
    assert row.resource_id == answer.json()["thread_id"] != OWN  # nobody has said whose OWN is


@pytest.mark.asyncio
async def test_many_codes_are_cut_after_a_whole_one(store):
    codes = [f"synthetic_code_number_{n}" for n in range(9)]
    await _post(await _app(Builder(degraded=codes)), CHAT, {"message": CALM_TEXT})
    reason = (await store.row()).details["reason_code"]
    assert reason.split(",") == codes[:5]


@pytest.mark.asyncio
async def test_a_turn_that_fails_leaves_a_failure(store):
    assert (await _post(await _app(Builder(fail=True)), CHAT, {"message": SECRET, "thread_id": OWN})).status_code == 200
    row = await store.row()
    assert (row.outcome, row.subject_user_id, row.resource_id) == ("failure", USER, OWN)
    assert row.details["reason_code"] == "internal_error"


@pytest.mark.asyncio
@pytest.mark.parametrize("code", ["graph_error", "turn_timeout"])
@pytest.mark.parametrize("send, thread_id", [
    (lambda app: _post(app, CHAT, {"message": SECRET, "thread_id": OWN}), OWN),
    (lambda app: _post(app, BATCH, [{"message": SECRET, "thread_id": OWN}]), OWN),
    (lambda app: _talk(app, chat(SECRET), answers=1), OWN_SOCKET)], ids=["chat", "batch", "socket"])
async def test_a_turn_that_the_builder_gave_up_leaves_a_failure(store, send, thread_id, code):
    """The real builder raises nothing then: it returns the safe reply, with the code."""
    await send(await _app(Builder(degraded=["synthetic_code", code])))
    row = await store.row()
    assert (row.outcome, row.subject_user_id, row.resource_id) == ("failure", USER, thread_id)
    assert row.details["reason_code"] == f"synthetic_code,{code}"


@pytest.mark.asyncio
async def test_a_turn_whose_client_leaves_has_a_row(store):
    builder = Builder(slow=(CALM_TEXT,))
    request = asyncio.create_task(_post(await _app(builder), CHAT, {"message": CALM_TEXT, "thread_id": OWN}))
    async with asyncio.timeout(10):
        while not builder.turns:
            await asyncio.sleep(0.01)
    request.cancel()
    await asyncio.wait({request})
    row = await store.row()
    assert (row.outcome, row.subject_user_id, row.resource_id) == ("failure", USER, OWN)


@pytest.mark.asyncio
@pytest.mark.parametrize("thread_id", [THEIRS, THEIR_SOCKET], ids=["bound", "by its name"])
@pytest.mark.parametrize("message", [CALM_TEXT, CRISIS_TEXT], ids=["calm", "crisis"])
async def test_a_message_for_a_foreign_thread_leaves_a_denied_row(store, thread_id, message):
    assert (await _post(await _app(), CHAT, {"message": message, "thread_id": thread_id})).status_code == 404
    row = await store.row()
    assert (row.event_type, row.outcome, row.actor_id, row.subject_user_id) == ("phi_write", "denied", USER, None)
    assert row.resource_id == thread_id
    assert (row.details["status_code"], row.details["reason_code"]) == (404, "THREAD_NOT_FOUND")


@pytest.mark.asyncio
@pytest.mark.parametrize("path, body, count", [
    (CHAT, {"message": CALM_TEXT, "thread_id": THEIRS}, 1), (BATCH, [{"message": CALM_TEXT}] * 3, 3)],
    ids=["chat", "batch"])
async def test_a_refusal_without_consent_leaves_one_denied_row(store, path, body, count):
    assert (await _post(await _app(user=_user(cns=NO_CONSENT)), path, body)).status_code == 403
    row = await store.row()
    # Nobody has compared the thread of the message with the caller.
    assert (row.outcome, row.actor_id, row.subject_user_id, row.resource_id) == ("denied", USER, USER, None)
    assert (row.details["status_code"], row.details["reason_code"]) == (403, "CONSENT_REQUIRED")
    assert row.details["count"] == count


# --- a batch ----------------------------------------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_each_message_of_a_batch_has_a_row(store):
    sent = [{"message": SECRET, "thread_id": OWN}, {"message": CALM_TEXT, "thread_id": THEIRS}, {"message": CALM_TEXT},
            {"message": CALM_TEXT, "thread_id": THEIRS}]
    answers = (await _post(await _app(), BATCH, sent)).json()
    rows = sorted(await store.rows(), key=lambda row: row.outcome == "denied")  # those are written one after the other
    assert [(row.outcome, row.subject_user_id, row.resource_id) for row in rows] == [
        ("success", USER, OWN), ("success", USER, answers[2]["thread_id"]), ("denied", None, THEIRS),
        ("denied", None, THEIRS)]
    assert {(row.action, row.details["status_code"], row.details["count"]) for row in rows} == {(f"POST {BATCH}", 200, 4)}
    assert [row.details.get("reason_code") for row in rows] == [None, None, "THREAD_NOT_FOUND", "THREAD_NOT_FOUND"]


@pytest.mark.asyncio
async def test_each_message_of_a_batch_whose_client_leaves_has_a_row(store):
    """Their turns have begun, and what they store stays: the rows cannot wait for the answer."""
    builder = Builder(slow=(CRISIS_TEXT,))
    sent = [{"message": SECRET, "thread_id": OWN}, {"message": CRISIS_TEXT, "thread_id": OWN_SOCKET},
            {"message": CALM_TEXT, "thread_id": THEIRS}]
    request = asyncio.create_task(_post(await _app(builder), BATCH, sent))
    async with asyncio.timeout(10):
        while len(builder.turns) < 2:
            await asyncio.sleep(0.01)
    assert not request.done()
    request.cancel()
    await asyncio.wait({request})
    rows = await store.rows()
    assert [(row.event_type, row.outcome, row.subject_user_id, row.resource_id, row.details["count"]) for row in rows] == [
        ("phi_write", "failure", USER, OWN, 3), ("phi_write", "failure", USER, OWN_SOCKET, 3),
        ("phi_write", "denied", None, THEIRS, 3)]


@pytest.mark.asyncio
async def test_a_message_of_a_batch_whose_user_may_not_chat_any_more_is_denied(store, monkeypatch):
    monkeypatch.setattr(api, "_may_still_chat", AsyncMock(return_value=False))
    answers = (await _post(await _app(Builder(seconds=0.1)), BATCH, [{"message": CALM_TEXT}] * 3)).json()
    assert answers[2]["degraded"] == ["auth_expired"]
    rows = await store.rows()
    assert [row.outcome for row in rows] == ["success", "success", "denied"]
    assert (rows[2].details["reason_code"], rows[2].subject_user_id) == ("auth_expired", USER)


def test_a_message_of_a_batch_that_is_cut_or_has_no_turn_has_a_row(store, virtual_time):
    async def work():
        answer = await _post(await _app(Builder(slow=(CRISIS_TEXT,))), BATCH, [{"message": CRISIS_TEXT}] * 3)
        for turn in list(api._background):
            turn.cancel()
        return answer.json(), await store.rows()
    (answers, rows), _ = virtual_time(work)
    assert [answer["degraded"] for answer in answers] == [["turn_timeout"]] * 3
    assert [(row.outcome, row.details["reason_code"], row.resource_id) for row in rows] == [
        ("failure", "turn_timeout", answer["thread_id"]) for answer in answers]


# --- the socket (ORCH-2) --------------------------------------------------------------------------------------------


async def _talk(app, *frames, answers, session=SESSION):
    """What one client hears who says ``frames``, waits for ``answers`` and then leaves."""
    wire = Wire(app, session)
    wire.say(*frames)
    heard = await wire.hear(1 + answers)
    wire.leave()
    await wire.ended()
    return heard[1:]


@pytest.mark.asyncio
async def test_each_turn_of_a_socket_has_a_row(store):
    frames = [chat(SECRET), {"type": "ping"}, "{", chat(CALM_TEXT, thread_id=OWN)]
    heard = await _talk(await _app(), *frames, answers=4)
    assert kinds(heard) == ["chat.response", "pong", "INVALID_FRAME", "chat.response"]
    rows = await store.rows()
    assert [(row.event_type, row.outcome, row.resource_id) for row in rows] == [
        ("phi_write", "success", OWN_SOCKET), ("phi_write", "success", OWN)]
    assert {(row.action, row.actor_id, row.subject_user_id, row.resource_type) for row in rows} == {
        (f"WS {WS_ROUTE}", USER, USER, "chat_turn")}
    assert rows[0].details == {"method": "WS", "route": WS_ROUTE}


@pytest.mark.asyncio
async def test_the_row_of_a_turn_does_not_wait_for_the_end_of_the_socket(store):
    app = await _app()
    app.state.replay_buffer = InMemoryReplayBufferStore(max_per_session=10)
    await _talk(app, chat("one"), answers=1)
    wire = Wire(app, SESSION, token="t&last_seq=0")
    await wire.hear(2)
    assert await _soon(store, 2) == "phi_read"
    wire.say(chat("two"))
    await wire.hear(1)
    assert await _soon(store, 3) == "phi_write" and not wire.handler.done()
    wire.leave()
    await wire.ended()


async def _soon(store, count):
    """The type of the row that makes ``count``."""
    async with asyncio.timeout(3):
        while len(store.records) < count:
            await asyncio.sleep(0.01)
    return store.records[-1]["event_type"]


@pytest.mark.asyncio
async def test_the_row_of_a_turn_has_the_ids_of_that_turn(store):
    ids = []

    class Noting(Builder):
        async def run_turn(self, **kw):
            context = structlog.contextvars.get_contextvars()
            ids.append((context["request_id"], context["correlation_id"]))
            return await super().run_turn(**kw)
    await _talk(await _app(Noting()), chat("one"), chat("two"), answers=2)
    assert [(row.request_id, row.correlation_id) for row in await store.rows()] == ids and len(set(ids)) == 2


@pytest.mark.asyncio
async def test_a_turn_that_fails_on_a_socket_leaves_a_failure(store):
    assert kinds(await _talk(await _app(Builder(fail=True)), chat(SECRET), answers=1)) == ["INTERNAL"]
    row = await store.row()
    assert (row.outcome, row.resource_id, row.details["reason_code"]) == ("failure", OWN_SOCKET, "internal_error")


@pytest.mark.asyncio
async def test_a_turn_whose_client_has_left_the_socket_has_a_row(store):
    class Leaving(Builder):
        async def run_turn(self, **kw):
            wire.leave()
            return await super().run_turn(**kw)
    wire = Wire(await _app(Leaving()), SESSION)
    wire.say(chat(CALM_TEXT))
    await wire.ended()
    row = await store.row()
    assert (row.outcome, row.resource_id) == ("success", OWN_SOCKET)


@pytest.mark.asyncio
@pytest.mark.parametrize("message", [CALM_TEXT, CRISIS_TEXT], ids=["calm", "crisis"])
async def test_a_frame_for_a_foreign_thread_leaves_a_denied_row(store, message):
    wire = Wire(await _app(), SESSION)
    wire.say(chat(message, thread_id=THEIRS))
    await wire.ended()
    assert wire.code == 4403
    row = await store.row()
    assert (row.event_type, row.outcome, row.actor_id, row.subject_user_id) == ("phi_write", "denied", USER, None)
    assert (row.resource_id, row.details["reason_code"]) == (THEIRS, "THREAD_NOT_FOUND")


@pytest.mark.asyncio
async def test_a_socket_for_a_thread_that_the_user_cannot_have_leaves_a_denied_row(store):
    registry = await _registry()
    registry._bindings[OWN_SOCKET] = await registry.get_binding(THEIRS, OTHER)
    wire = Wire(await _app(registry=registry), SESSION)
    await wire.ended()
    assert wire.code == 4403
    row = await store.row()
    assert (row.outcome, row.subject_user_id, row.resource_id) == ("denied", None, OWN_SOCKET) and row.correlation_id


@pytest.mark.asyncio
async def test_a_socket_without_consent_leaves_a_denied_row(store, jwt):
    jwt.return_value = token_ok(USER, cns=NO_CONSENT)
    wire = Wire(await _app(), SESSION)
    await wire.ended()
    row = await store.row()
    assert (row.outcome, row.actor_id, row.subject_user_id, row.resource_id) == ("denied", USER, USER, None)
    assert row.details["reason_code"] == "CONSENT_REQUIRED" and row.correlation_id


@pytest.mark.asyncio
async def test_a_socket_whose_new_token_has_no_consent_leaves_a_denied_row(store, jwt):
    jwt.side_effect = lambda token: token_ok(USER, cns=NO_CONSENT if token == "new" else {"ok": True})
    wire = Wire(await _app(), SESSION)
    wire.say({"type": "auth", "token": "new"})
    await wire.ended()
    assert wire.code == 4403
    row = await store.row()
    assert (row.outcome, row.subject_user_id, row.details["reason_code"]) == ("denied", USER, "CONSENT_REQUIRED")


@pytest.mark.asyncio
async def test_a_replay_leaves_one_read(store):
    app = await _app()
    app.state.replay_buffer = InMemoryReplayBufferStore(max_per_session=10)
    await _talk(app, chat("one"), chat("two"), chat("three"), answers=3)
    before = len(await store.rows())
    wire = Wire(app, SESSION, token="t&last_seq=1")
    assert kinds(await wire.hear(3)) == ["connected", "chat.response", "chat.response"]
    wire.leave()
    await wire.ended()
    [row] = (await store.rows())[before:]
    assert (row.event_type, row.outcome, row.resource_type) == ("phi_read", "success", "chat_history")
    assert (row.actor_id, row.subject_user_id, row.resource_id) == (USER, USER, OWN_SOCKET)
    assert row.details == {"method": "WS", "route": WS_ROUTE, "count": 2} and row.correlation_id


@pytest.mark.asyncio
@pytest.mark.parametrize("cursor", ["", "&last_seq=3"], ids=["no cursor", "nothing missed"])
async def test_a_socket_that_gets_nothing_again_leaves_no_row(store, cursor):
    app = await _app()
    app.state.replay_buffer = InMemoryReplayBufferStore(max_per_session=10)
    await _talk(app, chat("one"), chat("two"), chat("three"), answers=3)
    before = len(await store.rows())
    wire = Wire(app, SESSION, token=f"t{cursor}")
    await wire.hear(1)
    wire.leave()
    await wire.ended()
    assert before == 3 and len(await store.rows()) == before


class Impatient(Wire):
    """A client that is gone after it has heard ``hears`` frames."""

    def __init__(self, app, hears, **more):
        self._hears = hears
        super().__init__(app, SESSION, **more)

    async def _send(self, message):
        if message["type"] == "websocket.send" and self._sent.qsize() == self._hears:
            self.leave()
        await super()._send(message)


async def _missed_replies(store):
    """An app with three replies that a client can ask for again, and how many rows there are so far."""
    app = await _app()
    app.state.replay_buffer = InMemoryReplayBufferStore(max_per_session=10)
    await _talk(app, chat("one"), chat("two"), chat("three"), answers=3)
    return app, len(await store.rows())


@pytest.mark.asyncio
@pytest.mark.parametrize("heard, patient", [([], None), (["connected"], USER), (["connected", "chat.response"], USER)],
                         ids=["nothing", "no reply", "one reply"])
async def test_a_replay_that_the_client_does_not_get_is_a_failure(store, heard, patient):
    app, before = await _missed_replies(store)
    assert kinds(await Impatient(app, len(heard), token="t&last_seq=0").ended()) == heard
    [row] = (await store.rows())[before:]
    assert (row.event_type, row.outcome, row.actor_id, row.subject_user_id) == ("phi_read", "failure", USER, patient)
    assert (row.resource_id, row.details["count"]) == (OWN_SOCKET, 3) and row.correlation_id


@pytest.mark.asyncio
async def test_a_service_that_is_not_ready_replays_nothing_and_does_not_say_so(store):
    app, before = await _missed_replies(store)
    app.state.graph_builder = None
    assert kinds(await Wire(app, SESSION, token="t&last_seq=0").ended()) == ["connected", "INTERNAL"]
    [row] = (await store.rows())[before:]
    assert (row.event_type, row.outcome, row.subject_user_id) == ("phi_read", "failure", None)


@pytest.mark.asyncio
async def test_a_socket_whose_thread_is_refused_gets_no_replay(store):
    app, before = await _missed_replies(store)
    registry = app.state.thread_registry
    registry._bindings[OWN_SOCKET] = await registry.get_binding(THEIRS, OTHER)
    wire = Wire(app, SESSION, token="t&last_seq=0")
    assert kinds(await wire.ended()) == ["connected"] and wire.code == 4403
    rows = (await store.rows())[before:]
    assert [(row.event_type, row.outcome, row.subject_user_id, row.resource_id) for row in rows] == [
        ("phi_read", "failure", None, OWN_SOCKET), ("phi_write", "denied", None, OWN_SOCKET)]


# --- a crisis that is shown without a turn ----------------------------------------------------------------------------
# One row for each message that is shown one, whatever refused it. The 429 is in ``test_mvp_160_refused_chat_message.py``.


def _is_denied(row, code, status=None, route=WS_ROUTE, count=None):
    """The row of a message that got no turn: it is the caller's, and nobody has compared the thread that it names."""
    method = "WS" if route == WS_ROUTE else "POST"
    details = {"method": method, "route": route, "reason_code": code, "status_code": status, "count": count}
    return ((row.event_type, row.outcome, row.resource_type, row.resource_id) == ("phi_write", "denied", "chat_turn", None)
            and (row.actor_id, row.actor_type, row.subject_user_id) == (USER, "user", USER)
            and row.action == f"{method} {route}" and CRISIS_TEXT not in repr(row)
            and row.details == {key: value for key, value in details.items() if value is not None})


def _invalid(text, **more):
    return {"message": text, "thread_id": 7, **more}


@pytest.mark.asyncio
@pytest.mark.parametrize("path, body", [
    (CHAT, _invalid), (CHAT, lambda text: {"message": f"{CALM_TEXT}. " * 300 + text}),
    (BATCH, lambda text: [{"message": CALM_TEXT}, _invalid(text), {"message": text}]),
    (BATCH, lambda text: [{"message": text}] * 11)], ids=["a wrong field", "too long", "one of a batch", "too many"])
async def test_a_422_that_shows_a_crisis_leaves_one_row(store, path, body):
    app = await _app()
    calm = await _post(app, path, body(CALM_TEXT))
    assert (calm.status_code, calm.json()["crisis"]) == (422, None) and await store.rows() == []
    answer = await _post(app, path, body(CRISIS_TEXT))
    assert (answer.status_code, answer.json()["crisis"]["level"]) == (422, "HIGH")
    assert _is_denied(await store.row(), "VALIDATION_ERROR", 422, path)


@pytest.mark.asyncio
async def test_a_service_that_sends_for_the_user_is_the_actor_of_a_422(store):
    user = AuthenticatedUser(user_id=USER, token_type=TokenType.SERVICE, via_service="memory-service")
    await _post(await _app(user=user), CHAT, _invalid(CRISIS_TEXT))
    row = await store.row()
    assert (row.actor_id, row.actor_type, row.subject_user_id) == ("memory-service", "service", USER)


@pytest.mark.asyncio
async def test_a_caller_who_is_not_known_leaves_no_row(store, jwt):
    app = await _app()

    async def unknown():
        raise HTTPException(status_code=401)
    app.dependency_overrides[get_current_user] = unknown
    for body in ({"message": CRISIS_TEXT}, _invalid(CRISIS_TEXT)):
        assert (await _post(app, CHAT, body)).status_code == 401
    jwt.return_value = refused()
    wire = Wire(app, SESSION)
    assert await wire.ended() == [] and wire.code == 4401
    assert await store.rows() == []


def _limits(app, **limits):
    app.state.ws_limiter = WsLimiter(None, **{"max_per_user": 3, "max_frame_bytes": 8192, "messages_per_minute": 30, **limits})
    return app.state.ws_limiter


def _token_ends(jwt, after=1):
    """The token of the next socket holds for ``after`` checks."""
    checks = []

    def check(token):
        checks.append(token)
        return accepted() if len(checks) <= after else refused()
    jwt.side_effect = check


@pytest.mark.asyncio
@pytest.mark.parametrize("text", [CALM_TEXT, CRISIS_TEXT], ids=["calm", "crisis"])
@pytest.mark.parametrize("frame, limits, heard, code, closed", [
    (lambda text: chat(text, client_message_id=7), {}, ["INVALID_FRAME"], "INVALID_FRAME", None),
    (lambda text: chat(text, thread_id=7), {}, ["INVALID_FRAME"], "INVALID_FRAME", None),
    (lambda text: text, {}, ["INVALID_FRAME"], "INVALID_FRAME", None),
    (lambda text: {"type": "auth", "token": "new", "message": text}, {}, ["INVALID_FRAME"], "INVALID_FRAME", None),
    (lambda text: {"type": "other", "content": text}, {}, ["UNSUPPORTED_FRAME"], "UNSUPPORTED_FRAME", None),
    (chat, {"max_frame_bytes": 9}, ["INVALID_FRAME"], "INVALID_FRAME", None),
    (chat, {"messages_per_minute": 0}, ["RATE_LIMITED"], "RATE_LIMITED", None),
    (chat, "expired", ["AUTH_EXPIRED"], "auth_expired", 4401)],
    ids=["a wrong field", "a wrong thread", "no JSON", "a message in auth", "a wrong type", "too large", "over the limit",
         "expired token"])
async def test_a_refused_frame_that_shows_a_crisis_leaves_one_row(store, jwt, text, frame, limits, heard, code, closed):
    app = await _app()
    if limits == "expired":
        _token_ends(jwt)
    else:
        _limits(app, **limits)
    wire = Wire(app, SESSION)
    wire.say(frame(text))
    alerts = ["safety.alert"] if text == CRISIS_TEXT else []
    assert kinds(await wire.hear(1 + len(alerts) + 1)) == ["connected", *alerts, *heard]
    if not closed:
        wire.leave()
    await wire.ended()
    assert wire.code == closed
    if text == CRISIS_TEXT:
        row = await store.row()
        assert _is_denied(row, code) and row.request_id and row.correlation_id
    else:
        assert await store.rows() == []


@pytest.mark.asyncio
@pytest.mark.parametrize("first, second", [(CALM_TEXT, CRISIS_TEXT), (CRISIS_TEXT, CALM_TEXT), (CRISIS_TEXT, CRISIS_TEXT)],
                         ids=["second", "first", "both"])
async def test_each_message_over_the_limit_that_shows_a_crisis_has_its_row(store, first, second):
    app = await _app()
    _limits(app, messages_per_minute=0)
    wire = Wire(app, SESSION)
    wire.say(chat(first))
    await wire.hear(2 + (first == CRISIS_TEXT))
    rows = await store.rows()
    wire.say(chat(second))
    assert kinds(await wire.ended()) == ["safety.alert"] * (second == CRISIS_TEXT) and wire.code == 4429
    rows = await store.rows()
    assert len(rows) == [first, second].count(CRISIS_TEXT) and all(_is_denied(row, "RATE_LIMITED") for row in rows)


async def _idle(app, monkeypatch, jwt, wire):
    monkeypatch.setattr(api, "WS_IDLE_SECONDS", 0.05)


async def _expired_while_idle(app, monkeypatch, jwt, wire):
    _token_ends(jwt)
    monkeypatch.setattr(api, "WS_TOKEN_RECHECK_SECONDS", 0.05)


async def _over_the_cap(app, monkeypatch, jwt, wire):
    _limits(app, max_per_user=0)


async def _over_the_limit(app, monkeypatch, jwt, wire):
    _limits(app, messages_per_minute=0)
    wire.say(chat(CALM_TEXT), chat(CALM_TEXT))


def _closed_by_the_service(close_code):
    async def closed(app, monkeypatch, jwt, wire):
        limiter = _limits(app)

        async def close():
            async with asyncio.timeout(5):
                while not wire.greeted_at:
                    await asyncio.sleep(0.01)
            await limiter.close_user(USER, close_code)
        wire.closer = asyncio.create_task(close())
    return closed


@pytest.mark.asyncio
@pytest.mark.parametrize("text", [CALM_TEXT, CRISIS_TEXT], ids=["calm", "crisis"])
@pytest.mark.parametrize("end, code, closed", [
    (_idle, "IDLE_TIMEOUT", 1000), (_expired_while_idle, "auth_expired", 4401), (_over_the_cap, "TOO_MANY_CONNECTIONS", 4429),
    (_over_the_limit, "RATE_LIMITED", 4429), (_closed_by_the_service(4401), "auth_expired", 4401),
    (_closed_by_the_service(1001), "CLOSED_BY_SERVER", 1001)],
    ids=["idle", "expired", "too many sockets", "too many messages", "erased user", "closed"])
async def test_a_message_that_crosses_the_close_and_shows_a_crisis_leaves_one_row(store, monkeypatch, jwt, text, end, code,
                                                                                closed):
    app = await _app()
    app.state.replay_buffer = InMemoryReplayBufferStore(max_per_session=10)
    wire = Wire(app, SESSION, crosses=[chat(text)])
    await end(app, monkeypatch, jwt, wire)
    await wire.ended()
    assert wire.code == closed
    if text == CRISIS_TEXT:
        row = await store.row()
        assert _is_denied(row, code) and row.correlation_id
    else:
        assert await store.rows() == []


@pytest.mark.asyncio
@pytest.mark.parametrize("text", [CALM_TEXT, CRISIS_TEXT], ids=["calm", "crisis"])
@pytest.mark.parametrize("close_code, code", [(4401, "auth_expired"), (1001, "CLOSED_BY_SERVER")],
                         ids=["erased user", "closed"])
async def test_a_message_that_was_read_when_the_service_closes_the_socket_leaves_one_row(store, jwt, text, close_code,
                                                                                       code):
    """Its token is still checked then: it gets no turn, and does not wait for the close."""
    app = await _app()
    limiter, checked = _limits(app), []

    async def check(token):
        checked.append(token)
        if len(checked) == 2:  # that of the message; the first is that of the socket
            asyncio.get_running_loop().call_soon(lambda: checked.append(
                asyncio.ensure_future(limiter.close_user(USER, close_code))))
            await asyncio.sleep(0.05)
        return accepted()
    jwt.side_effect = check
    wire = Wire(app, SESSION)
    wire.say(chat(text))
    heard = kinds(await wire.ended())
    crisis = text == CRISIS_TEXT
    assert heard == ["connected", *["safety.alert"] * crisis, *["AUTH_EXPIRED"] * (close_code == 4401)]
    assert wire.code == close_code and app.state.graph_builder.turns == []
    if crisis:
        row = await store.row()
        assert _is_denied(row, code) and row.request_id and row.correlation_id
    else:
        assert await store.rows() == []


@pytest.mark.asyncio
async def test_a_message_that_waits_in_a_socket_over_the_cap_leaves_one_row(store):
    app = await _app()
    _limits(app, max_per_user=0)
    wire = Wire(app, SESSION)
    wire.say(chat(CRISIS_TEXT), chat(CRISIS_TEXT))  # one alert, and one page
    assert kinds(await wire.ended()) == ["safety.alert"] and wire.code == 4429
    assert _is_denied(await store.row(), "TOO_MANY_CONNECTIONS")


class Unreading(Wire):
    """A client that takes no ``safety.alert``: ``sending`` is set when the first one begins, and it never ends."""

    def __init__(self, *args, **kwargs):
        self.sending = asyncio.Event()
        super().__init__(*args, **kwargs)

    async def _send(self, message):
        if message["type"] == "websocket.send" and json.loads(message["text"])["type"] == "safety.alert":
            self.sending.set()
            await asyncio.Event().wait()
        await super()._send(message)


@pytest.mark.asyncio
@pytest.mark.parametrize("limits, said, code", [
    ({}, [chat(CRISIS_TEXT, thread_id=7)], "INVALID_FRAME"),
    ({"messages_per_minute": 0}, [chat(CALM_TEXT), chat(CRISIS_TEXT)], "RATE_LIMITED"),
    ({"max_per_user": 0}, [chat(CRISIS_TEXT)], "TOO_MANY_CONNECTIONS")],
    ids=["the socket stays open", "the message closes the socket", "the socket was closing"])
async def test_a_stop_while_the_alert_of_a_refused_message_is_sent_keeps_its_row(store, limits, said, code):
    app = await _app()
    _limits(app, **limits)
    wire = Unreading(app, SESSION)
    wire.say(*said)
    async with asyncio.timeout(5):
        await wire.sending.wait()
    wire.handler.cancel()
    await asyncio.wait({wire.handler})
    assert wire.handler.cancelled() and _is_denied(await store.row(), code)


@pytest.mark.asyncio
async def test_a_crisis_message_that_a_client_left_behind_leaves_one_row(store):
    """A client that comes back gets the alert, or has it on another socket: whether it was seen is not known here."""
    class Leaving(Builder):
        async def run_turn(self, **kw):
            wire.leave()
            return await super().run_turn(**kw)
    wire = Wire(await _app(Leaving()), SESSION)
    wire.say(chat(CALM_TEXT), chat(CRISIS_TEXT))
    await wire.ended()
    turn, left = await store.rows()
    assert (turn.outcome, turn.resource_id) == ("success", OWN_SOCKET)
    assert _is_denied(left, "SOCKET_ENDED") and left.correlation_id == turn.correlation_id


@pytest.mark.asyncio
@pytest.mark.parametrize("crosses", [(), [chat(CRISIS_TEXT)]], ids=["one message", "two messages"])
@pytest.mark.parametrize("refusal", ["consent", "consent of a new token", "consent at the message", "thread of the socket",
                                     "thread of the frame"])
async def test_a_refusal_of_the_user_or_the_thread_counts_for_one_message(store, jwt, refusal, crosses):
    """Its row is that of the first message that is shown a crisis. A later one has its own."""
    app = await _app()
    said = [chat(CRISIS_TEXT)]
    if refusal == "consent":
        jwt.return_value = token_ok(USER, cns=NO_CONSENT)
    elif refusal == "consent of a new token":
        jwt.side_effect = lambda token: token_ok(USER, cns=NO_CONSENT if token == "new" else {"ok": True})
        said.insert(0, {"type": "auth", "token": "new"})
    elif refusal == "consent at the message":
        checks = iter([True])
        jwt.side_effect = lambda token: token_ok(USER, cns={"ok": next(checks, False)})
    elif refusal == "thread of the socket":
        app.state.thread_registry._bindings[OWN_SOCKET] = await app.state.thread_registry.get_binding(THEIRS, OTHER)
    else:
        said = [chat(CRISIS_TEXT, thread_id=THEIRS)]
    wire = Wire(app, SESSION, crosses=crosses)
    wire.say(*said)
    heard = kinds(await wire.ended())
    assert heard.count("safety.alert") == 1 and wire.code == 4403
    first, *more = await store.rows()
    consent = refusal.startswith("consent")
    code = "CONSENT_REQUIRED" if consent else "THREAD_NOT_FOUND"
    assert (first.outcome, first.details["reason_code"], first.subject_user_id) == ("denied", code, USER if consent else None)
    assert len(more) == len(crosses) and all(_is_denied(row, code) and row.correlation_id for row in more)


@pytest.mark.asyncio
@pytest.mark.parametrize("thread, code", [(None, "CONSENT_REQUIRED"), (THEIRS, "THREAD_NOT_FOUND")],
                         ids=["consent at the message", "thread of the frame"])
async def test_a_crisis_message_after_a_calm_refused_one_has_its_own_row(store, jwt, thread, code):
    """The row of the calm message does not stand for the one that crosses the close and is shown a crisis."""
    app = await _app()
    if not thread:
        checks = iter([True])
        jwt.side_effect = lambda token: token_ok(USER, cns={"ok": next(checks, False)})
    wire = Wire(app, SESSION, crosses=[chat(CRISIS_TEXT)])
    wire.say(chat(CALM_TEXT, **({"thread_id": thread} if thread else {})))
    await wire.ended()
    assert wire.code == 4403 and len(app.state.graph_builder.paged) == 1
    calm, crisis = await store.rows()
    assert (calm.outcome, calm.details["reason_code"]) == ("denied", code)
    assert _is_denied(crisis, code) and crisis.correlation_id


@pytest.mark.asyncio
async def test_two_crisis_messages_that_a_closing_socket_reads_apart_have_a_row_each(store):
    """The first waits in the socket, the second crosses the close: two pages, so two rows."""
    app = await _app()
    _limits(app, max_per_user=0)
    wire = Wire(app, SESSION, crosses=[chat(CRISIS_TEXT)])
    wire.say(chat(CRISIS_TEXT))
    await wire.ended()
    rows = await store.rows()
    assert wire.code == 4429 and len(app.state.graph_builder.paged) == 2
    assert len(rows) == 2 and all(_is_denied(row, "TOO_MANY_CONNECTIONS") for row in rows)


@pytest.mark.asyncio
@pytest.mark.parametrize("send, code", [
    (lambda app: _post(app, CHAT, {"message": CRISIS_TEXT}), "internal_error"),
    (lambda app: _post(app, BATCH, [{"message": CRISIS_TEXT}]), "internal_error"),
    (lambda app: _talk(app, chat(CRISIS_TEXT), answers=2), "internal_error")], ids=["chat", "batch", "socket"])
async def test_a_turn_that_fails_and_shows_a_crisis_has_no_second_row(store, send, code):
    await send(await _app(Builder(fail=True)))
    row = await store.row()
    assert (row.outcome, row.details["reason_code"], bool(row.resource_id)) == ("failure", code, True)


# --- refused messages cannot push out the rows of others, and lose none of their own ----------------------------------


def _lost(logs):
    return [entry["error_type"] for entry in logs if entry["event"] == "audit_write_failed"]


def _failures():
    return AUDIT_WRITE_FAILURES.labels(service="orchestrator-service")._value.get()


def _actors(records):
    return [record["actor_id"] for record in records]


def _as(user_id):
    return AuthenticatedUser(user_id=user_id, token_type=TokenType.ACCESS)


@pytest.mark.parametrize("seconds", [0.0, 0.005, 0.1, 0.5])
def test_refused_messages_close_together_have_a_row_each(store, virtual_time, seconds):
    """The next one is refused while the row of the one before is still written."""
    async def work():
        store.seconds = seconds
        counts = []

        async def noted():
            counts.append(len(await store.rows()))
        app = await _app()
        assert kinds(await _talk(app, CRISIS_TEXT, CRISIS_TEXT, answers=4)).count("safety.alert") == 2
        await noted()
        answers = await asyncio.gather(*(_post(app, CHAT, _invalid(CRISIS_TEXT)) for _ in range(3)))
        assert all(answer.json()["crisis"] for answer in answers)
        await noted()
        _limits(app, messages_per_minute=0)
        wire = Wire(app, SESSION)
        wire.say(chat(CRISIS_TEXT), chat(CRISIS_TEXT))
        assert kinds(await wire.ended()).count("safety.alert") == 2 and wire.code == 4429
        await noted()
        return counts
    with capture_logs() as logs:
        assert virtual_time(work)[0] == [2, 5, 7]
    assert _lost(logs) == [] and len({record["event_id"] for record in store.written}) == 7


def test_the_rows_of_refused_messages_are_written_one_at_a_time_and_the_users_take_turns(store, virtual_time):
    """Over REST and sockets together. The rows of a turn do not wait for them."""
    async def work():
        store.hung = True
        mine, theirs = await _app(), await _app(user=_as(OTHER))
        await _post(mine, CHAT, _invalid(CRISIS_TEXT))
        await _post(mine, BATCH, [_invalid(CRISIS_TEXT)])
        await _talk(mine, CRISIS_TEXT, CRISIS_TEXT, answers=4)
        await _post(theirs, CHAT, _invalid(CRISIS_TEXT))
        await asyncio.sleep(0.1)
        refused_only = _actors(store.records)
        await _post(theirs, CHAT, {"message": CRISIS_TEXT, "thread_id": THEIRS})
        await asyncio.sleep(0.1)
        with_a_turn = _actors(store.records)
        await asyncio.sleep(4)  # the writer has given up the first one
        store.hung = False
        rows = await store.rows()
        return refused_only, with_a_turn, [(row.actor_id, row.details.get("reason_code")) for row in rows]
    with capture_logs() as logs:
        (refused_only, with_a_turn, rows), _ = virtual_time(work)
    assert refused_only == [USER] and with_a_turn == [USER, OTHER]
    assert rows == [(USER, "VALIDATION_ERROR"), (OTHER, None), (USER, "VALIDATION_ERROR"), (OTHER, "VALIDATION_ERROR"),
                    (USER, "INVALID_FRAME"), (USER, "INVALID_FRAME")]
    # Those that hung: that of the first message, and that of the turn. The queue goes on after them.
    assert _lost(logs) == ["TimeoutError"] * 2


@pytest.mark.parametrize("refusal", ["a long session", "a NUL in the session", "no consent"])
def test_a_user_who_opens_one_refused_socket_after_the_other_pushes_out_no_row(store, virtual_time, jwt, refusal):
    """No limit holds for them: their sockets are closed before the first message, and are not counted any more."""
    session = {"a long session": "s" * 300, "a NUL in the session": "a\x00"}.get(refusal, SESSION)
    if refusal == "no consent":
        jwt.return_value = token_ok(USER, cns=NO_CONSENT)

    async def work():
        store.seconds = 0.05
        mine, theirs = await _app(), await _app(user=_as(OTHER))
        _limits(mine)
        wires = []
        for _ in range(300):
            wires.append(Wire(mine, session))
            await asyncio.sleep(0.02)  # three at a time are allowed
        before = len(store.written)
        assert (await _post(theirs, CHAT, {"message": CRISIS_TEXT, "thread_id": THEIRS})).status_code == 200
        assert (await _post(theirs, CHAT, _invalid(CRISIS_TEXT))).json()["crisis"]
        for wire in wires:
            await wire.ended()
        await store.rows()
        return before, {wire.code for wire in wires}
    with capture_logs() as logs:
        (before, codes), _ = virtual_time(work)
    actors = _actors(store.written)
    assert codes == {4403}
    assert before < 250 and actors.count(USER) == 300 and _lost(logs) == []
    assert actors[before:before + 6].count(OTHER) == 2


@pytest.mark.parametrize("refusal, path, body, requests", [
    ("foreign thread", BATCH, [{"message": CALM_TEXT, "thread_id": THEIRS}] * 10, 6),
    ("no consent", CHAT, {"message": CALM_TEXT}, 60)], ids=["batches", "no consent"])
def test_the_refused_requests_of_one_user_push_out_no_row(store, virtual_time, refusal, path, body, requests):
    """The rate limiter lets them through, and counts a batch, which has up to ten rows, as one request."""
    async def work():
        store.seconds = 0.2
        mine = await _app(user=_user(cns=NO_CONSENT) if refusal == "no consent" else None)
        theirs = await _app(user=_as(OTHER))
        await asyncio.gather(*(_post(mine, path, body) for _ in range(requests)))
        await _post(theirs, CHAT, {"message": CRISIS_TEXT, "thread_id": THEIRS})
        await asyncio.sleep(0.5)
        soon = _actors(store.written).count(OTHER)
        await store.rows()
        return soon
    with capture_logs() as logs:
        assert virtual_time(work)[0] == 1
    assert _actors(store.written).count(USER) == 60 and _lost(logs) == []


def test_the_refused_messages_of_many_users_push_out_no_row(store, virtual_time):
    async def work():
        store.seconds = 0.2
        app = await _app()
        for number in range(100):
            user = _as(f"9b4e1f5a-0000-4000-8000-{number:012d}")
            app.dependency_overrides[get_current_user] = lambda user=user: user
            assert (await _post(app, CHAT, _invalid(CRISIS_TEXT))).json()["crisis"]
        app.dependency_overrides[get_current_user] = lambda: _as(OTHER)
        await _post(app, CHAT, {"message": CRISIS_TEXT, "thread_id": THEIRS})
        await asyncio.sleep(0.5)
        soon = _actors(store.written).count(OTHER)
        await store.rows()
        return soon
    with capture_logs() as logs:
        assert virtual_time(work)[0] == 1
    assert len(store.written) == 101 and _lost(logs) == []


def test_a_refusal_without_consent_over_rest_keeps_its_row_too(store, virtual_time):
    async def work():
        store.hung = True
        app = await _app(user=_user(cns=NO_CONSENT))
        for _ in range(2):
            answer = await _post(app, CHAT, {"message": CRISIS_TEXT})
            assert answer.status_code == 403 and answer.json()["crisis"]
        await store.rows()
        return [json.loads(record["details"])["reason_code"] for record in store.records]
    assert virtual_time(work)[0] == ["CONSENT_REQUIRED"] * 2


def test_a_full_queue_takes_a_row_from_the_user_who_has_the_most(store, virtual_time, monkeypatch):
    """The newest one. The loss is counted like that of any other row."""
    monkeypatch.setattr(api, "_refused_rows", api._RefusedRows(4))
    failures = _failures()

    async def work():
        store.seconds = 0.05
        mine, theirs = await _app(), await _app(user=_as(OTHER))
        lost = []
        sender = iter(range(9))

        async def as_sent(*args, **kwargs):
            structlog.contextvars.bind_contextvars(request_id=f"request-{next(sender)}")
            return CRISIS
        monkeypatch.setattr(api, "_crisis_of_refused", as_sent)
        for app, path in ((mine, CHAT),) * 5 + ((mine, BATCH), (theirs, CHAT), (theirs, CHAT), (theirs, BATCH)):
            body = _invalid(CRISIS_TEXT)
            assert (await _post(app, path, body if path == CHAT else [body])).json()["crisis"]
            await asyncio.sleep(0)
            lost.append(_failures() - failures)
        rows = await store.rows()
        return lost, [(row.actor_id, row.action) for row in rows]
    with capture_logs(processors=[structlog.contextvars.merge_contextvars]) as logs:
        (lost, rows), _ = virtual_time(work)
    # One is written and four wait; then the batch of USER has no place, OTHER gets two, and has as many as USER.
    assert lost == [0] * 5 + [1, 2, 3, 4]
    assert rows == [(USER, f"POST {CHAT}"), (USER, f"POST {CHAT}"), (OTHER, f"POST {CHAT}"), (USER, f"POST {CHAT}"),
                    (OTHER, f"POST {CHAT}")]
    assert _lost(logs) == ["QueueFull"] * 4 and USER not in repr(logs)
    # Each loss has the id of the request whose row is lost, and not of the one that took its place.
    assert [entry["request_id"] for entry in logs if entry["event"] == "audit_write_failed"] == [
        "request-5", "request-4", "request-3", "request-8"]
    assert api.MAX_WAITING_REFUSED_ROWS >= 1000


def test_users_with_one_row_each_do_not_push_each_other_out(store, virtual_time, monkeypatch):
    monkeypatch.setattr(api, "_refused_rows", api._RefusedRows(2))

    async def work():
        store.seconds = 0.05
        app = await _app()
        for number in range(4):
            app.dependency_overrides[get_current_user] = lambda number=number: _as(f"9b4e1f5a-0000-4000-8000-{number:012d}")
            await _post(app, CHAT, _invalid(CRISIS_TEXT))
        return [int(row.actor_id[-1]) for row in await store.rows()]
    assert virtual_time(work)[0] == [0, 1, 2]


@pytest.mark.parametrize("refusal", ["no consent", "thread of the socket"])
@pytest.mark.parametrize("full", [False, True], ids=["place", "no place"])
def test_a_message_has_its_own_row_when_that_of_the_refusal_is_lost(store, virtual_time, jwt, monkeypatch, refusal, full):
    """Two sockets are refused while the row of an earlier one is written. The second one's client then writes."""
    monkeypatch.setattr(api, "_refused_rows", api._RefusedRows(1 if full else 9))
    if refusal == "no consent":
        jwt.return_value = token_ok(USER, cns=NO_CONSENT)
    session = SESSION if refusal == "no consent" else "s" * 300

    async def work():
        store.seconds = 0.2
        app = await _app()
        wires = []
        for _ in range(3):
            wires.append(Wire(app, session))
            await wires[-1].hear(1)  # the error of the refusal, or ``connected``
            await asyncio.sleep(0.01)
        await asyncio.sleep(0.7)
        before = len(store.written)
        wires[-1].say(chat(CRISIS_TEXT))
        assert kinds(await wires[-1].ended()) == ["safety.alert"] and wires[-1].code == 4403
        for wire in wires:
            await wire.ended()
        return before, len(await store.rows())
    with capture_logs() as logs:
        assert virtual_time(work)[0] == ((2, 3) if full else (3, 3))
    assert _lost(logs) == ["QueueFull"] * full


async def _everything_refused():
    """A crisis message in one refusal of each kind, and what the clients got."""
    app = await _app()
    got = [(await _post(app, path, body)).status_code for path, body in (
        (CHAT, _invalid(CRISIS_TEXT)), (BATCH, [_invalid(CRISIS_TEXT)]))]
    got += kinds(await _talk(app, CRISIS_TEXT, answers=2))
    for limits in ({"messages_per_minute": 0}, {"max_per_user": 0}):
        _limits(app, **limits)
        wire = Wire(app, SESSION, crosses=[chat(CRISIS_TEXT)])
        wire.say(chat(CALM_TEXT), chat(CRISIS_TEXT))
        got += [*kinds(await wire.ended()), wire.code]
    return got


@pytest.mark.parametrize("trouble", ["hung", "fails"])
def test_no_refusal_waits_for_its_row(store, virtual_time, trouble):
    before, seconds = virtual_time(_everything_refused)
    setattr(store, trouble, True)
    after, slower = virtual_time(_everything_refused)
    assert after == before and abs(slower - seconds) < 0.05
    assert before == [422, 422, "safety.alert", "INVALID_FRAME", "connected", "RATE_LIMITED", "safety.alert", 4429,
                      "safety.alert", 4429]


# --- what a row says --------------------------------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_a_session_name_of_the_client_is_only_stored_as_its_digest(store):
    """A client picks the session of a socket: the text could be a name, and the trail holds ids and codes only."""
    app = await _app()
    named = f"{USER}:Jane Synthetic"
    await _post(app, CHAT, {"message": CALM_TEXT, "thread_id": named})
    await _read(app, named)
    await _read(app, SECRET)
    digest, other = (f"sha256:{hashlib.sha256(text.encode()).hexdigest()}" for text in (named, SECRET))
    rows = await store.rows()
    assert [row.resource_id for row in rows] == [digest, digest, other]
    assert "Jane" not in repr(rows) and SECRET not in repr(rows)


@pytest.mark.asyncio
async def test_no_row_and_no_line_of_it_holds_what_was_said(store, capsys):
    store.fails = True
    app = await _app(Builder(fail=True))
    await _post(app, CHAT, {"message": SECRET, "session_id": SECRET, "thread_id": SECRET})
    await _post(app, BATCH, [{"message": SECRET, "session_id": SECRET}, {"message": SECRET, "thread_id": SECRET}])
    await _talk(app, chat(SECRET), answers=1)
    await _read(app, OWN)
    rows = await store.rows()
    assert len(rows) == 5 and SECRET not in repr(rows)
    lines = [line for line in capsys.readouterr().out.splitlines() if "audit" in line]
    assert SECRET not in "".join(lines)


# --- nothing waits for a row ------------------------------------------------------------------------------------------


@pytest.mark.asyncio
@pytest.mark.parametrize("method, path, query, body", [
    ("POST", CHAT, "", {"message": CRISIS_TEXT}), ("POST", CHAT, "", {"message": CRISIS_TEXT, "thread_id": THEIRS}),
    ("POST", BATCH, "", [{"message": CRISIS_TEXT}] * 2), ("GET", HISTORY, f"thread_id={OWN}", None)],
    ids=["chat", "refused chat", "batch", "history"])
async def test_the_answer_is_sent_before_the_row_is_written(store, method, path, query, body):
    events, sent = [], json.dumps(body).encode() if body else b""
    store.on_append = lambda: events.append("row")
    asked = [{"type": "http.request", "body": sent, "more_body": False}]

    async def receive():
        return asked.pop() if asked else await asyncio.Event().wait()

    async def send(message):
        if message["type"] == "http.response.body" and not message.get("more_body"):
            await asyncio.sleep(0.05)  # a slow client
            events.append("answer")
    scope = {"type": "http", "asgi": {"version": "3.0"}, "http_version": "1.1", "method": method, "scheme": "http",
             "path": path, "raw_path": path.encode(), "root_path": "", "query_string": query.encode(),
             "headers": [(b"content-type", b"application/json")], "client": ("test", 1), "server": ("test", 80)}
    await (await _app())(scope, receive, send)
    await store.rows()
    assert events[0] == "answer" and set(events[1:]) == {"row"}


async def _everything():
    """One request of each kind, and what the clients got."""
    app = await _app()
    app.state.replay_buffer = InMemoryReplayBufferStore(max_per_session=10)
    got = [(await _post(app, path, body)).status_code for path, body in (
        (CHAT, {"message": CRISIS_TEXT, "thread_id": OWN}), (CHAT, {"message": CRISIS_TEXT, "thread_id": THEIRS}),
        (BATCH, [{"message": CRISIS_TEXT}, {"message": CRISIS_TEXT, "thread_id": THEIRS}]))]
    got += [(await _read(app, thread_id)).status_code for thread_id in (OWN, THEIRS)]
    got += kinds(await _talk(app, chat(CRISIS_TEXT), chat(CRISIS_TEXT), answers=4))
    wire = Wire(app, SESSION, token="t&last_seq=0")
    wire.say(chat(CRISIS_TEXT, thread_id=THEIRS))
    got += kinds(await wire.hear(6))
    await wire.ended()
    return got, wire.code


@pytest.mark.parametrize("trouble", ["hung", "fails"])
def test_a_store_that_hangs_or_fails_changes_no_answer_and_no_time(store, virtual_time, trouble):
    async def timed():
        clock = asyncio.get_running_loop().time
        started = clock()
        answers, seconds = await _everything(), clock() - started
        await store.rows()
        return answers, seconds
    (before, seconds), _ = virtual_time(timed)
    rows = len(store.records)
    setattr(store, trouble, True)
    (after, slower), _ = virtual_time(timed)
    assert before == ([200, 404, 200, 200, 404, *["safety.alert", "chat.response"] * 2,
                       "connected", *["safety.alert", "chat.response"] * 2, "safety.alert"], 4403)
    assert after == before and abs(slower - seconds) < 0.05
    # The store was asked for every row.
    assert rows == 10 and len(store.records) == 2 * rows


# --- the stop ---------------------------------------------------------------------------------------------------------


def test_a_stop_waits_for_the_rows_that_are_still_written(store, virtual_time):
    async def work():
        await _post(await _app(), CHAT, {"message": CALM_TEXT})
        await api.finish_audit_rows()
        return len(store.records), len(api._audit_rows)
    assert virtual_time(work)[0] == (1, 0)
    store.hung = True
    (_, left), seconds = virtual_time(work)
    # The writer has given up by then, and has reported the row as lost.
    assert left == 0 and 4 < seconds < 5


def test_a_stop_writes_the_rows_that_wait_and_reports_those_that_it_cannot(store, virtual_time):
    async def work(seconds):
        store.seconds = seconds
        app = await _app()
        for _ in range(9):
            await _post(app, CHAT, _invalid(CRISIS_TEXT))
        await api.finish_audit_rows()
        return len(store.written)
    with capture_logs() as logs:
        assert virtual_time(lambda: work(0.1))[0] == 9 and _lost(logs) == []
    store.written.clear()
    store._slots = asyncio.Semaphore(2)
    with capture_logs() as logs:
        written, seconds = virtual_time(lambda: work(1.0))
    assert written == 4 and seconds < 5 and len(_lost(logs)) == 5
    # Nothing is left for the next one.
    store._slots = asyncio.Semaphore(2)
    store.written.clear()
    assert virtual_time(lambda: work(0.1))[0] == 9


def test_the_service_waits_for_its_rows_after_everything_that_can_add_one(monkeypatch):
    source = "\n".join(line for line in open(main.__file__, encoding="utf-8") if "register_shutdown(" in line)
    names = [line.split('"')[1] for line in source.splitlines() if '"' in line]
    # Closers run in reverse order.
    assert names.index("audit_rows") < names.index("memory_writes") < names.index("refused_screens")
    assert main.finish_audit_rows is api.finish_audit_rows


# --- every route ------------------------------------------------------------------------------------------------------

_NO_ROW = {
    ("POST", f"{BASE}/sessions"): "makes new ids for the caller; it keeps no text and reads nothing of a patient",
    ("GET", f"{BASE}/agents"): "a fixed list",
    **{("GET", path): "the runtime's own page: no patient data"
       for path in ("/live", "/ready", "/health", "/metrics", "/openapi.json", "/docs", "/docs/oauth2-redirect", "/redoc")},
}
_AUDITED = {
    ("POST", CHAT): lambda app: _post(app, CHAT, {"message": CALM_TEXT}),
    ("POST", BATCH): lambda app: _post(app, BATCH, [{"message": CALM_TEXT}]),
    ("GET", HISTORY_ROUTE): lambda app: _read(app, OWN),
    ("WS", WS_ROUTE): lambda app: _talk(app, chat(CALM_TEXT), answers=1),
}


def test_every_route_is_audited_or_says_why_it_needs_no_row():
    """A new route fails here until it is in one of the two lists; one in ``_AUDITED`` must also leave a row below."""
    running = {(method, route.path) for route in main.app.routes
               for method in (getattr(route, "methods", None) or {"WS"}) - {"HEAD"}}
    assert running == set(_AUDITED) | set(_NO_ROW) and not set(_AUDITED) & set(_NO_ROW)


@pytest.mark.asyncio
@pytest.mark.parametrize("route", _AUDITED, ids=lambda route: " ".join(route))
async def test_every_audited_route_leaves_a_row_that_names_it(store, route):
    await _AUDITED[route](await _app())
    row = await store.row()
    assert row.action == " ".join(route) and row.writer_service == "orchestrator-service"
