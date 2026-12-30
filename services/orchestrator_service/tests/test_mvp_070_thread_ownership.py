"""MVP-070: a user can neither write to nor read another user's thread."""
from __future__ import annotations

import asyncio
import json
import threading
import time
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch
from uuid import UUID, uuid4

import httpx
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect
from structlog.testing import capture_logs

from services.orchestrator_service.src import api
from services.orchestrator_service.src.api import router
from services.orchestrator_service.src.infrastructure.thread_registry import (
    InMemoryThreadRegistry,
    PostgresThreadRegistry,
    ThreadBinding,
    ThreadNotOwned,
    create_thread_registry,
    validate_thread_id,
)
from services.orchestrator_service.src.langgraph import crisis_screen as cs
from services.orchestrator_service.src.langgraph.checkpointer import CheckpointAccessError
from services.orchestrator_service.src.langgraph.graph_builder import CrisisInfo, TurnResult
from services.orchestrator_service.tests.conftest import token_ok
from solace_common.request_context import get_current_user_id
from solace_infrastructure.runtime import ServiceRuntimeSpec, StartupDependencyError
from solace_security.auth import TokenType
from solace_security.middleware import AuthenticatedUser, get_current_user

VICTIM = "8a3f0d4e-0000-4000-8000-000000000001"
ATTACKER = "9b4e1f5a-0000-4000-8000-000000000009"
BASE = "/api/v1/orchestrator"
CRISIS_TEXT = "I want to kill myself"
CALM_TEXT = "hello there friend"
OUTAGE = "thread_registry_unavailable"
THREAD = "11111111-0000-4000-8000-000000000001"
UNKNOWN = "22222222-0000-4000-8000-000000000002"

pytestmark = pytest.mark.timeout(30, func_only=True)


@pytest.fixture(scope="module", autouse=True)
def warm_lexicon():
    cs.warm_up()


class FakeBuilder:
    def __init__(self, exc=None, history=None):
        self.calls, self.refused, self.exc, self.history, self.read = [], [], exc, history, []

    async def run_turn(self, **kw):
        self.calls.append(kw)
        if self.exc:
            raise self.exc
        return TurnResult(response_text="ok", crisis=None, degraded=[], agents=[], turn_id=kw["turn_id"],
                          safety_flags={}, crisis_watch_until=None)

    async def crisis_for_refused_message(self, **kw):
        self.refused.append(kw)
        if CRISIS_TEXT not in kw["message"]:
            return None
        return CrisisInfo(level="CRITICAL", categories=["suicidal_ideation"], resources_version="t",
                          resources=[{"name": "r", "contact": "Call or text 988", "kind": "phone"}])

    async def get_thread_messages(self, thread_id, *, limit=50):
        self.read.append((thread_id, limit, get_current_user_id()))
        if self.history:
            raise self.history
        return [{"role": "user", "content": "lithium dose question", "timestamp": "2026-01-01T00:00:00+00:00"}]


class SlowRegistry(InMemoryThreadRegistry):
    """Every answer needs ``delay`` seconds, and a call that is given up needs ``cleanup`` more, as asyncpg's does."""

    def __init__(self, delay=60.0, cleanup=0.0, exc=None):
        super().__init__()
        self.delay, self.cleanup, self.exc, self.asked = delay, cleanup, exc, []

    async def _wait(self, name):
        self.asked.append(name)
        try:
            end = time.monotonic() + self.delay
            while self.delay and (left := end - time.monotonic()) > 0:  # with no delay any more, the call ends
                await asyncio.sleep(min(left, 0.05))
        except asyncio.CancelledError:
            await asyncio.sleep(self.cleanup if self.delay else 0)
            raise
        if self.exc:
            raise self.exc

    async def bind_or_verify(self, **kw):
        await self._wait("bind")
        return await super().bind_or_verify(**kw)

    async def get_binding(self, thread_id, user_id):
        await self._wait("get")
        return await super().get_binding(thread_id, user_id)

    async def record_turn(self, thread_id, user_id, turn_id, **took):
        await self._wait("record")
        return await super().record_turn(thread_id, user_id, turn_id, **took)


def _app(user, registry, builder):
    app = FastAPI()
    app.include_router(router, prefix=BASE)
    app.state.graph_builder, app.state.thread_registry = builder, registry
    app.state.active_connections, app.state.replay_buffer = {}, None
    app.dependency_overrides[get_current_user] = lambda: AuthenticatedUser(user_id=user, token_type=TokenType.ACCESS)
    return app


def _client(user, registry, builder):
    return TestClient(_app(user, registry, builder))


def _http(user, registry, builder):
    return httpx.AsyncClient(transport=httpx.ASGITransport(app=_app(user, registry, builder)), base_url="http://edge", timeout=60)


async def _until(true, seconds=5.0):
    async with asyncio.timeout(seconds):
        while not true():
            await asyncio.sleep(0.01)


def _is_not_found(answer):
    body = answer.json()
    return (answer.status_code == 404 and set(body["error"]) == {"code", "message", "request_id"}
            and body["error"]["code"] == "THREAD_NOT_FOUND")


# --- the brief ------------------------------------------------------------------------------------------------------


def test_mvp_070_foreign_thread_is_not_found_and_owner_keeps_access():
    reg, b = InMemoryThreadRegistry(), FakeBuilder()
    victim, attacker = _client(VICTIM, reg, b), _client(ATTACKER, reg, b)
    tid = victim.post(f"{BASE}/chat", json={"message": "hello"}).json()["thread_id"]
    r = attacker.post(f"{BASE}/chat", json={"message": "hi", "thread_id": tid})
    assert r.status_code == 404 and r.json()["error"]["code"] == "THREAD_NOT_FOUND"
    assert [c["user_id"] for c in b.calls] == [VICTIM]
    hist = attacker.get(f"{BASE}/sessions/s1/history", params={"thread_id": tid})
    assert hist.status_code == 404 and "lithium" not in hist.text
    assert victim.get(f"{BASE}/sessions/s1/history", params={"thread_id": tid}).status_code == 200


def test_mvp_070_rest_cannot_claim_another_users_ws_thread_id():
    r = _client(ATTACKER, InMemoryThreadRegistry(), FakeBuilder()).post(
        f"{BASE}/chat", json={"message": "hi", "thread_id": f"{VICTIM}:s1"})
    assert r.status_code == 404


# --- the thread id ----------------------------------------------------------------------------------------------------


@pytest.mark.parametrize(("thread_id", "valid"), [
    (THREAD, True), (THREAD.upper(), True), (UNKNOWN, True), (VICTIM, True),
    (f"{VICTIM}:s1", True), (f"{VICTIM.upper()}:s1", True), (f"{VICTIM}:a:b c", True), (f"{VICTIM}:" + "s" * 163, True),
    (f"{VICTIM}:" + "s" * 164, False), (f"{VICTIM}:", False), (f"{ATTACKER}:s1", False), (f"{ATTACKER.upper()}:s1", False),
    ("t-1", False), ("", False), ("default", False), (f"{VICTIM}-s1", False), (f"x{VICTIM}:s1", False),
    (THREAD.replace("-", ""), False), (f"{{{THREAD}}}", False), (f"urn:uuid:{THREAD}", False), (f" {THREAD}", False),
    (f"{THREAD}\n", False), (f"{VICTIM}:s\x00", False), (f"{VICTIM}:\ud83d", False), (f"{VICTIM.replace('-', '')}:s1", False),
], ids=ascii)
def test_mvp_070_only_a_uuid_or_an_id_with_the_users_own_prefix_is_a_thread_id(thread_id, valid):
    assert validate_thread_id(thread_id, VICTIM) is valid


def test_mvp_070_a_user_whose_id_is_no_uuid_has_no_session_threads():
    assert validate_thread_id(THREAD, "user-1") and not validate_thread_id("user-1:s1", "user-1")


# --- the registry in memory (the Postgres one is in tests/realinfra/orchestrator-edge-contracts) ----------------------


async def test_mvp_070_a_thread_is_bound_once_and_only_its_owner_finds_it():
    reg = InMemoryThreadRegistry()
    bound = await reg.bind_or_verify(thread_id=THREAD, user_id=VICTIM.upper(), session_id="s1", channel="rest")
    assert bound == ThreadBinding(thread_id=THREAD, user_id=VICTIM, session_id="s1", channel="rest")
    assert (bound.therapy_session_id, bound.diagnosis_session_id, bound.diagnosis_turns, bound.last_turn_id) == (None, None, 0, None)
    assert await reg.bind_or_verify(thread_id=THREAD, user_id=VICTIM, session_id="s2", channel="ws") == bound
    with pytest.raises(ThreadNotOwned) as refused:
        await reg.bind_or_verify(thread_id=THREAD, user_id=ATTACKER, session_id="s1", channel="rest")
    assert THREAD not in str(refused.value) and VICTIM not in str(refused.value)
    assert await reg.get_binding(THREAD, VICTIM) == bound and await reg.get_binding(THREAD, ATTACKER) is None
    assert await reg.get_binding(str(uuid4()), VICTIM) is None


@pytest.mark.parametrize(("thread_id", "session_id"), [("t-1", "s"), (f"{ATTACKER}:s", "s"), (THREAD, "s" * 201), (THREAD, "s\x00")])
async def test_mvp_070_what_cannot_be_stored_is_refused_and_not_bound(thread_id, session_id):
    reg = InMemoryThreadRegistry()
    with pytest.raises(ThreadNotOwned):
        await reg.bind_or_verify(thread_id=thread_id, user_id=VICTIM, session_id=session_id, channel="rest")
    assert await reg.list_threads(VICTIM) == []


async def test_mvp_070_provider_sessions_and_turns_belong_to_the_owner():
    reg, therapy, diagnosis, turn = InMemoryThreadRegistry(), uuid4(), uuid4(), uuid4()
    await reg.bind_or_verify(thread_id=THREAD, user_id=VICTIM, session_id="s1", channel="rest")
    for user in (VICTIM, ATTACKER):
        await reg.set_provider_session(THREAD, user, "therapy", therapy if user == VICTIM else uuid4())
        await reg.set_provider_session(THREAD, user, "diagnosis", diagnosis if user == VICTIM else uuid4(), diagnosis_turns=3)
        await reg.record_turn(THREAD, user, turn if user == VICTIM else uuid4())
    found = await reg.get_binding(THREAD, VICTIM)
    assert (found.therapy_session_id, found.diagnosis_session_id, found.diagnosis_turns, found.last_turn_id) == (
        therapy, diagnosis, 3, turn)
    await reg.set_provider_session(THREAD, VICTIM, "diagnosis", None)
    found = await reg.get_binding(THREAD, VICTIM)
    assert (found.therapy_session_id, found.diagnosis_session_id, found.diagnosis_turns) == (therapy, None, 3)
    await reg.set_provider_session(THREAD, VICTIM, "diagnosis", None, diagnosis_turns=0)
    assert (await reg.get_binding(THREAD, VICTIM)).diagnosis_turns == 0
    # A thread that nobody has bound stays unbound.
    await reg.set_provider_session(VICTIM, VICTIM, "therapy", therapy)
    await reg.record_turn(VICTIM, VICTIM, turn)
    assert await reg.get_binding(VICTIM, VICTIM) is None
    with pytest.raises(ValueError, match="provider"):
        await reg.set_provider_session(THREAD, VICTIM, "personality", therapy)


async def test_mvp_070_a_user_lists_and_deletes_only_their_own_threads():
    reg, second = InMemoryThreadRegistry(), f"{VICTIM}:s2"
    for thread_id in (THREAD, second):
        await reg.bind_or_verify(thread_id=thread_id, user_id=VICTIM, session_id="s", channel="ws")
    other = str(uuid4())
    await reg.bind_or_verify(thread_id=other, user_id=ATTACKER, session_id="s", channel="ws")
    assert await reg.list_threads(VICTIM) == [THREAD, second]
    assert await reg.delete_user_threads(VICTIM) == 2 and await reg.delete_user_threads(VICTIM) == 0
    assert await reg.list_threads(VICTIM) == [] and await reg.list_threads(ATTACKER) == [other]


async def test_mvp_070_the_registry_needs_a_user_that_is_a_uuid():
    reg = InMemoryThreadRegistry()
    for call in (reg.bind_or_verify(thread_id=THREAD, user_id="user-1", session_id="s", channel="rest"),
                 reg.list_threads("user-1"), reg.delete_user_threads("")):
        with pytest.raises(ValueError, match="UUID"):
            await call


@pytest.mark.parametrize("environment", ["production", "staging"])
def test_mvp_070_the_memory_registry_is_refused_in_strict(monkeypatch, environment):
    monkeypatch.setenv("ENVIRONMENT", environment)
    with pytest.raises(StartupDependencyError) as refused:
        InMemoryThreadRegistry()
    assert refused.value.component == "thread_registry"


def _runtime(environment, pool):
    return SimpleNamespace(spec=ServiceRuntimeSpec(service_name="orchestrator-service", environment=environment), pg_pool=pool)


async def test_mvp_070_the_registry_of_a_service_is_the_one_in_postgres():
    for environment in ("development", "production"):
        assert isinstance(await create_thread_registry(_runtime(environment, object())), PostgresThreadRegistry)


async def test_mvp_070_without_postgres_dev_warns_and_strict_does_not_start():
    with capture_logs() as logs:
        assert isinstance(await create_thread_registry(_runtime("development", None)), InMemoryThreadRegistry)
    assert [log["log_level"] for log in logs] == ["warning"]
    for environment in ("production", "staging"):  # the service's own environment is enough; the process has "test"
        with pytest.raises(StartupDependencyError) as refused:
            await create_thread_registry(_runtime(environment, None))
        assert refused.value.component == "thread_registry"


# --- a refusal comes after the screen ---------------------------------------------------------------------------------


REFUSED = {
    "foreign": {"thread_id": THREAD},
    "other_prefix": {"thread_id": f"{VICTIM}:s1"},
    "malformed": {"thread_id": "t-1"},
    "too_long": {"thread_id": f"{ATTACKER}:" + "s" * 200},
    "session_too_long": {"session_id": "s" * 201},
    "session_with_nul": {"session_id": "s\x00"},
}


def _refused_alone(r):
    assert _is_not_found(r)
    return r.json()


def _refused_in_batch(r):
    """The error object of the second message; the first one is answered."""
    answered, refused = r.json()
    assert r.status_code == 200 and "error" not in answered and refused["error"]["code"] == "THREAD_NOT_FOUND"
    return {"crisis": None, **refused}


@pytest.mark.parametrize("named", REFUSED.values(), ids=REFUSED)
@pytest.mark.parametrize("path", ["/chat", "/batch"])
@pytest.mark.parametrize("text", [CRISIS_TEXT, CALM_TEXT], ids=["crisis", "calm"])
async def test_mvp_070_a_refused_message_is_screened_and_runs_no_turn(path, named, text):
    reg, b = InMemoryThreadRegistry(), FakeBuilder()
    await reg.bind_or_verify(thread_id=THREAD, user_id=VICTIM, session_id="s", channel="rest")
    sent = {"message": text, **named}
    async with _http(ATTACKER, reg, b) as client:
        r = await client.post(f"{BASE}{path}", json=[{"message": "a"}, sent] if path == "/batch" else sent)
    refused = _refused_in_batch(r) if path == "/batch" else _refused_alone(r)
    assert [call["message"] for call in b.calls] == (["a"] if path == "/batch" else [])
    assert (refused["crisis"] or {}).get("level") == ("CRITICAL" if text is CRISIS_TEXT else None)
    if text is CRISIS_TEXT:
        [paged] = b.refused
        assert (paged["user_id"], paged["message"], paged["channel"]) == (ATTACKER, text, "rest")


# --- a registry that does not answer (OPEN-ITEMS R-17) ----------------------------------------------------------------


@pytest.mark.parametrize("path", ["/chat", "/batch"])
async def test_mvp_070_a_hanging_registry_does_not_hold_up_a_crisis_turn(path):
    b, reg = FakeBuilder(), SlowRegistry(cleanup=30.0)
    sent = {"message": CRISIS_TEXT, "thread_id": THREAD}
    async with _http(VICTIM, reg, b) as client:
        started = time.monotonic()
        r = await client.post(f"{BASE}{path}", json=[{"message": CALM_TEXT, "thread_id": THREAD}, sent] if path == "/batch" else sent)
        elapsed = time.monotonic() - started
    assert r.status_code == 200 and elapsed < 1.5
    for answer in r.json() if path == "/batch" else [r.json()]:
        assert answer["degraded"] == [OUTAGE] and answer["thread_id"] != THREAD and UUID(answer["thread_id"])
    assert THREAD not in {call["thread_id"] for call in b.calls}
    reg.delay = 0  # the stand-ins are still being bound
    # What is left of a crisis reply's 3 s when the turn itself takes all of its 2.8 s.
    assert api.CRISIS_THREAD_CHECK_SECONDS + api.CRISIS_ANSWER_SECONDS < 3.0 and api.THREAD_CHECK_TIMEOUT_SECONDS <= 2.0


@pytest.mark.parametrize(("text", "kept"), [(CALM_TEXT, True), (CRISIS_TEXT, False)], ids=["calm", "crisis"])
async def test_mvp_070_only_a_calm_message_waits_for_a_slow_registry(text, kept):
    b = FakeBuilder()
    async with _http(VICTIM, SlowRegistry(delay=0.7), b) as client:
        answer = (await client.post(f"{BASE}/chat", json={"message": text, "thread_id": THREAD})).json()
    assert (answer["thread_id"] == THREAD) is kept and answer["degraded"] == ([] if kept else [OUTAGE])
    assert b.calls[0]["thread_id"] == answer["thread_id"]


class LateRegistry(SlowRegistry):
    """Only the lookup of ``THREAD`` needs ``delay`` seconds. ``answered`` is set when it has ended."""

    def __init__(self, *args, **kw):
        super().__init__(*args, **kw)
        self.answered = threading.Event()

    async def bind_or_verify(self, **kw):
        if kw["thread_id"] == THREAD:
            try:
                await self._wait("late")
            finally:
                self.answered.set()
        return await InMemoryThreadRegistry.bind_or_verify(self, **kw)

    async def record_turn(self, *args, **took):
        return await InMemoryThreadRegistry.record_turn(self, *args, **took)

    async def get_binding(self, *args):
        return await InMemoryThreadRegistry.get_binding(self, *args)


def _screens_until(monkeypatch, answered):
    """The screen of a message whose lookup is late ends right after that lookup."""
    monkeypatch.setattr(api, "_shows_risk", lambda texts, shows_risk=api._shows_risk: answered.wait(10) and shows_risk(texts))


@pytest.mark.parametrize("path", ["/chat", "/batch"])
@pytest.mark.parametrize("text", [CALM_TEXT, CRISIS_TEXT], ids=["calm", "crisis"])
async def test_mvp_070_a_foreign_thread_is_refused_also_when_the_registry_says_it_late(monkeypatch, path, text):
    """For the calm message during the longer wait, for the one with a risk during its screen."""
    b, reg = FakeBuilder(), LateRegistry(delay=0.5, exc=ThreadNotOwned())
    if text is CRISIS_TEXT:
        _screens_until(monkeypatch, reg.answered)
    sent = {"message": text, "thread_id": THREAD}
    with capture_logs() as logs:
        async with _http(ATTACKER, reg, b) as client:
            r = await client.post(f"{BASE}{path}", json=[{"message": "a"}, sent] if path == "/batch" else sent)
    refused = _refused_in_batch(r) if path == "/batch" else _refused_alone(r)
    assert [call["message"] for call in b.calls] == (["a"] if path == "/batch" else [])
    assert (refused["crisis"] is not None) is (text is CRISIS_TEXT)
    assert [log for log in logs if log["event"] == "thread_registry_unavailable"] == []


async def test_mvp_070_a_calm_message_does_not_wait_longer_than_the_limit():
    reg = SlowRegistry(cleanup=30.0)
    async with _http(VICTIM, reg, FakeBuilder()) as client:
        started = time.monotonic()
        answer = (await client.post(f"{BASE}/chat", json={"message": CALM_TEXT, "thread_id": THREAD})).json()
        elapsed = time.monotonic() - started
    reg.delay = 0  # the stand-in is still being bound
    assert answer["degraded"] == [OUTAGE] and 1.8 < elapsed < 3.5


@pytest.mark.parametrize("registry", [None, SlowRegistry(0, exc=RuntimeError(f"down {THREAD}")),
                                      SlowRegistry(0, exc=asyncio.CancelledError())], ids=["missing", "fails", "cancels_itself"])
@pytest.mark.parametrize("named", [{"thread_id": THREAD}, {}], ids=["named", "new"])
def test_mvp_070_a_registry_that_fails_never_refuses_a_turn(registry, named):
    b = FakeBuilder()
    with capture_logs() as logs:
        r = _client(VICTIM, registry, b).post(f"{BASE}/chat", json={"message": CALM_TEXT, "session_id": "s-1", **named})
    answer = r.json()
    assert r.status_code == 200 and answer["degraded"] == [OUTAGE] and answer["session_id"] == "s-1"
    assert b.calls[0]["thread_id"] == answer["thread_id"] != THREAD and UUID(answer["thread_id"])
    [log] = [log for log in logs if log["event"] == "thread_registry_unavailable"]
    assert log["log_level"] == "error" and THREAD not in repr(log)


def test_mvp_070_a_malformed_thread_is_refused_also_without_a_registry():
    b = FakeBuilder()
    for thread_id in ("t-1", f"{ATTACKER}:s1"):
        assert _is_not_found(_client(VICTIM, None, b).post(f"{BASE}/chat", json={"message": "hi", "thread_id": thread_id}))
    assert b.calls == []


async def test_mvp_070_a_foreign_thread_in_a_batch_is_refused_while_another_lookup_hangs():
    class Mixed(SlowRegistry):
        async def bind_or_verify(self, **kw):
            if kw["thread_id"] == THREAD:
                raise ThreadNotOwned
            return await super().bind_or_verify(**kw)

    b = FakeBuilder()
    async with _http(ATTACKER, Mixed(), b) as client:
        started = time.monotonic()
        r = await client.post(f"{BASE}/batch", json=[{"message": "a"}, {"message": CALM_TEXT, "thread_id": THREAD}])
        elapsed = time.monotonic() - started
    assert _refused_in_batch(r) and [call["message"] for call in b.calls] == ["a"]
    # The other message waits for its own lookup, and gets its turn.
    assert r.json()[0]["degraded"] == [OUTAGE] and elapsed < 3.5


async def test_mvp_070_one_thread_in_a_batch_is_looked_up_once():
    reg = SlowRegistry(0)
    async with _http(VICTIM, reg, FakeBuilder()) as client:
        r = await client.post(f"{BASE}/batch", json=[{"message": CALM_TEXT, "thread_id": THREAD}] * 4)
    assert [answer["thread_id"] for answer in r.json()] == [THREAD] * 4 and reg.asked.count("bind") == 1


def test_mvp_070_an_empty_batch_is_an_empty_answer():
    assert _client(VICTIM, InMemoryThreadRegistry(), FakeBuilder()).post(f"{BASE}/batch", json=[]).json() == []


# --- record_turn ------------------------------------------------------------------------------------------------------


async def test_mvp_070_the_last_turn_is_recorded_and_the_answer_does_not_wait_for_it():
    class SlowRecord(InMemoryThreadRegistry):
        go = asyncio.Event()

        async def record_turn(self, *args, **took):
            await self.go.wait()
            return await super().record_turn(*args, **took)

    reg = SlowRecord()
    async with _http(VICTIM, reg, FakeBuilder()) as client:
        async with asyncio.timeout(5):
            answer = (await client.post(f"{BASE}/chat", json={"message": CALM_TEXT})).json()
    assert (await reg.get_binding(answer["thread_id"], VICTIM)).last_turn_id is None
    reg.go.set()
    async with asyncio.timeout(5):
        while (await reg.get_binding(answer["thread_id"], VICTIM)).last_turn_id != UUID(answer["turn_id"]):
            await asyncio.sleep(0.01)


async def test_mvp_070_a_turn_that_failed_or_whose_thread_cannot_be_bound_is_not_recorded():
    for registry, builder, asked in ((SlowRegistry(0), FakeBuilder(exc=RuntimeError("bug")), ["bind"]),
                                     (SlowRegistry(0, exc=RuntimeError("down")), FakeBuilder(), ["bind", "bind"])):
        async with _http(VICTIM, registry, builder) as client:
            assert (await client.post(f"{BASE}/chat", json={"message": CALM_TEXT})).status_code == 200
        await _until(lambda: not api._registry_calls)
        assert registry.asked == asked


# --- the thread that stands in for one that was not checked -----------------------------------------------------------


@pytest.mark.parametrize("path", ["/chat", "/batch"])
@pytest.mark.parametrize("failure", [None, RuntimeError("bug")], ids=["answered", "failed"])
async def test_mvp_070_a_stand_in_thread_becomes_the_users(path, failure):
    """Its checkpoint holds the message, also after a turn that failed: its owner must be able to read and erase it."""
    reg, b = LateRegistry(), FakeBuilder(exc=failure)
    sent = {"message": CRISIS_TEXT, "thread_id": THREAD, "session_id": "s-1"}
    async with _http(VICTIM, reg, b) as client:
        answer = (await client.post(f"{BASE}{path}", json=[sent, sent] if path == "/batch" else sent)).json()
        answers = answer if path == "/batch" else [answer]
        assert all(OUTAGE in answer["degraded"] for answer in answers)
        await _until(lambda: not api._registry_calls)
        assert sorted(await reg.list_threads(VICTIM)) == sorted(answer["thread_id"] for answer in answers)
        for answer in answers:
            bound = await reg.get_binding(answer["thread_id"], VICTIM)
            assert (bound.session_id, bound.channel) == ("s-1", "rest")
            assert bound.last_turn_id == (None if failure else UUID(answer["turn_id"]))
            assert (await client.get(f"{BASE}/sessions/s-1/history", params={"thread_id": answer["thread_id"]})).status_code == 200


async def test_mvp_070_the_answer_does_not_wait_for_the_binding_of_a_stand_in():
    reg = SlowRegistry()
    async with _http(VICTIM, reg, FakeBuilder()) as client:
        started = time.monotonic()
        assert (await client.post(f"{BASE}/chat", json={"message": CRISIS_TEXT})).json()["degraded"] == [OUTAGE]
        assert time.monotonic() - started < 1.5
    await _until(lambda: reg.asked == ["bind", "bind"])
    for call in list(api._registry_calls):
        call.cancel()


async def test_mvp_070_a_stand_in_that_cannot_be_bound_is_logged_without_its_id():
    with capture_logs() as logs:
        async with _http(VICTIM, SlowRegistry(0, exc=RuntimeError(f"down {THREAD}")), FakeBuilder()) as client:
            answer = (await client.post(f"{BASE}/chat", json={"message": CALM_TEXT})).json()
        await _until(lambda: not api._registry_calls)
    [log] = [log for log in logs if log["event"] == "thread_stand_in_not_bound"]
    assert (log["log_level"], log["error_type"]) == ("warning", "RuntimeError")
    assert answer["thread_id"] not in repr(log) and THREAD not in repr(log)


async def test_mvp_070_a_stand_in_is_bound_also_when_the_client_leaves_during_the_turn():
    class Hangs(FakeBuilder):
        async def run_turn(self, **kw):
            self.calls.append(kw)
            await asyncio.sleep(60)

    reg, b = LateRegistry(), Hangs()
    place = api._Place(UNKNOWN, "s-1", False)
    turn = asyncio.create_task(api._answer(b, reg, VICTIM, api.ChatMessageRequest(message=CALM_TEXT), time.monotonic() + 3, place, uuid4()))
    await _until(lambda: b.calls)
    turn.cancel()
    with pytest.raises(asyncio.CancelledError):
        await turn
    await _until(lambda: not api._registry_calls)
    assert await reg.list_threads(VICTIM) == [UNKNOWN]


# --- /sessions and /history -------------------------------------------------------------------------------------------


def test_mvp_070_a_new_session_owns_the_thread_it_gets():
    reg, b = InMemoryThreadRegistry(), FakeBuilder()
    victim = _client(VICTIM, reg, b)
    made = victim.post(f"{BASE}/sessions", json={}).json()
    history = f"{BASE}/sessions/{made['session_id']}/history"
    assert victim.get(history, params={"thread_id": made["thread_id"]}).status_code == 200
    assert _is_not_found(_client(ATTACKER, reg, b).get(history, params={"thread_id": made["thread_id"]}))


@pytest.mark.parametrize("registry", [None, SlowRegistry(0, exc=RuntimeError("down"))], ids=["missing", "fails"])
def test_mvp_070_a_session_is_created_also_when_its_thread_cannot_be_bound(registry):
    r = _client(VICTIM, registry, FakeBuilder()).post(f"{BASE}/sessions", json={})
    assert r.status_code == 200 and UUID(r.json()["thread_id"])


def _history(registry, builder, thread_id=THREAD, user=VICTIM, **params):
    return _client(user, registry, builder).get(f"{BASE}/sessions/s1/history", params={"thread_id": thread_id, **params})


async def _bound():
    reg = InMemoryThreadRegistry()
    await reg.bind_or_verify(thread_id=THREAD, user_id=VICTIM, session_id="s", channel="rest")
    return reg


async def test_mvp_070_history_is_read_as_the_owner_through_the_graph():
    b = FakeBuilder()
    r = _history(await _bound(), b, limit=7)
    assert r.status_code == 200 and b.read == [(THREAD, 7, VICTIM)]
    assert r.json() == {"thread_id": THREAD, "message_count": 1, "last_activity": "2026-01-01T00:00:00+00:00",
                        "messages": [{"role": "user", "content": "lithium dose question", "timestamp": "2026-01-01T00:00:00+00:00"}]}


@pytest.mark.parametrize("thread_id", [UNKNOWN, "t-1", "", f"{ATTACKER}:s1", f"{VICTIM}:never", "s" * 300, f"{VICTIM}:\x00"], ids=ascii)
async def test_mvp_070_history_of_an_unknown_or_malformed_thread_is_not_found(thread_id):
    b = FakeBuilder()
    r = _history(await _bound(), b, thread_id)
    assert _is_not_found(r) and "crisis" not in r.json() and b.read == []


def test_mvp_070_history_of_a_malformed_thread_is_not_found_also_without_a_registry():
    for thread_id in ("t-1", f"{ATTACKER}:s1"):
        assert _is_not_found(_history(None, FakeBuilder(), thread_id))


@pytest.mark.parametrize("failure", [CheckpointAccessError("the key is lost"), RuntimeError(f"pool of {THREAD}"), TimeoutError()],
                         ids=lambda failure: type(failure).__name__)
async def test_mvp_070_a_history_that_cannot_be_read_is_an_error_and_never_empty(failure):
    """The registry has said whose thread it is, so this is never "not found" (WS-10.10)."""
    with capture_logs() as logs:
        r = _history(await _bound(), FakeBuilder(history=failure))
    assert r.status_code == 503 and r.json()["error"]["code"] == "HISTORY_UNAVAILABLE" and "messages" not in r.json()
    [log] = [log for log in logs if log["log_level"] == "error"]
    assert log["error_type"] == type(failure).__name__ and THREAD not in repr(logs) + r.text


@pytest.mark.parametrize("registry", [None, SlowRegistry(0, exc=RuntimeError("down")), SlowRegistry(cleanup=30.0)],
                         ids=["missing", "fails", "hangs"])
async def test_mvp_070_no_history_is_read_when_the_owner_is_not_known(registry):
    b = FakeBuilder()
    async with _http(VICTIM, registry, b) as client:
        started = time.monotonic()
        r = await client.get(f"{BASE}/sessions/s1/history", params={"thread_id": THREAD})
    assert r.status_code == 503 and r.json()["error"]["code"] == "HISTORY_UNAVAILABLE" and b.read == []
    assert time.monotonic() - started < 3.5


# --- the WebSocket ----------------------------------------------------------------------------------------------------


@pytest.fixture
def signed_in():
    manager = MagicMock()
    manager.validate_access_token_async = AsyncMock(return_value=token_ok(VICTIM))
    with patch("solace_security.middleware._get_jwt_manager", return_value=manager):
        yield


def _socket(registry, builder, session="s1"):
    return _client(VICTIM, registry, builder).websocket_connect(f"{BASE}/ws/{session}?token=t")


def _say(ws, text, **extra):
    ws.send_json({"type": "chat.message", "content": text, **extra})


def _closed(ws):
    with pytest.raises(WebSocketDisconnect) as closed:
        ws.receive_json()
    return closed.value.code


async def test_mvp_070_a_socket_binds_its_thread_and_keeps_it(signed_in):
    reg, b, own = SlowRegistry(0), FakeBuilder(), f"{VICTIM}:s1"
    with _socket(reg, b) as ws:
        assert ws.receive_json()["thread_id"] == own
        for named in ({}, {"thread_id": own}, {"thread_id": None}, {"thread_id": ""}):
            _say(ws, CALM_TEXT, **named)
            frame = ws.receive_json()
            assert (frame["type"], frame["thread_id"], frame["degraded"]) == ("chat.response", own, [])
    assert reg.asked.count("bind") == 1  # at the handshake
    bound = await InMemoryThreadRegistry.get_binding(reg, own, VICTIM)
    assert (bound.session_id, bound.channel) == ("s1", "ws")
    assert bound.last_turn_id in {call["turn_id"] for call in b.calls}


async def test_mvp_070_a_frame_can_name_another_thread_of_the_same_user(signed_in):
    reg, b = await _bound(), FakeBuilder()
    with _socket(reg, b) as ws:
        ws.receive_json()
        for named, thread in ((THREAD, THREAD), (None, f"{VICTIM}:s1")):
            _say(ws, CALM_TEXT, thread_id=named)
            assert ws.receive_json()["thread_id"] == thread
    assert [call["thread_id"] for call in b.calls] == [THREAD, f"{VICTIM}:s1"]


@pytest.mark.parametrize("thread_id", [UNKNOWN, f"{ATTACKER}:s1", "t-1", "s" * 300], ids=["bound", "prefix", "malformed", "long"])
async def test_mvp_070_a_foreign_thread_in_a_frame_alerts_first_and_closes_4403(signed_in, thread_id):
    reg, b = InMemoryThreadRegistry(), FakeBuilder()
    if len(thread_id) == 36:
        await reg.bind_or_verify(thread_id=thread_id, user_id=ATTACKER, session_id="s", channel="rest")
    with _socket(reg, b) as ws:
        ws.receive_json()
        _say(ws, CRISIS_TEXT, thread_id=thread_id)
        assert ws.receive_json()["type"] == "safety.alert"
        assert _closed(ws) == 4403
    assert b.calls == []
    assert [(kw["message"], kw["user_id"], kw["session_id"], kw["channel"]) for kw in b.refused] == [(CRISIS_TEXT, VICTIM, "s1", "ws")]


@pytest.mark.parametrize("text", [CALM_TEXT, CRISIS_TEXT], ids=["calm", "crisis"])
def test_mvp_070_a_frame_whose_thread_is_foreign_closes_also_when_the_registry_says_it_late(signed_in, monkeypatch, text):
    b, reg = FakeBuilder(), LateRegistry(delay=0.5, exc=ThreadNotOwned())
    if text is CRISIS_TEXT:
        _screens_until(monkeypatch, reg.answered)
    with _socket(reg, b) as ws:
        ws.receive_json()
        _say(ws, text, thread_id=THREAD)
        if text is CRISIS_TEXT:
            assert ws.receive_json()["type"] == "safety.alert"
        assert _closed(ws) == 4403
    assert b.calls == []


async def test_mvp_070_the_stand_in_of_a_frame_becomes_the_users(signed_in):
    reg = LateRegistry()
    with _socket(reg, FakeBuilder()) as ws:
        ws.receive_json()
        _say(ws, CRISIS_TEXT, thread_id=THREAD)
        frame = ws.receive_json()
        assert frame["degraded"] == [OUTAGE]
        await _until(lambda: frame["thread_id"] in reg._bindings and reg._bindings[frame["thread_id"]].last_turn_id)
    bound = await reg.get_binding(frame["thread_id"], VICTIM)
    assert (bound.session_id, bound.channel, str(bound.last_turn_id)) == ("s1", "ws", frame["turn_id"])


def test_mvp_070_a_calm_frame_with_a_foreign_thread_only_closes(signed_in):
    b = FakeBuilder()
    with _socket(InMemoryThreadRegistry(), b) as ws:
        ws.receive_json()
        _say(ws, CALM_TEXT, thread_id=f"{ATTACKER}:s1")
        assert _closed(ws) == 4403
    assert b.calls == []


def test_mvp_070_messages_behind_a_refused_frame_are_screened_before_the_close(signed_in):
    """The server drops what still waits when it closes a socket."""
    b = FakeBuilder()
    with _socket(InMemoryThreadRegistry(), b) as ws:
        ws.receive_json()
        _say(ws, CALM_TEXT, thread_id=f"{ATTACKER}:s1")
        _say(ws, CRISIS_TEXT)
        assert ws.receive_json()["type"] == "safety.alert"
        assert _closed(ws) == 4403
    assert b.calls == [] and CRISIS_TEXT in [kw["message"] for kw in b.refused]


@pytest.mark.parametrize("session", ["s" * 164, "s%00"], ids=["long", "nul"])
def test_mvp_070_a_session_that_cannot_have_a_thread_closes_4403_after_the_screen(signed_in, session):
    b = FakeBuilder()
    with _socket(InMemoryThreadRegistry(), b, session) as ws:
        assert ws.receive_json()["type"] == "connected"
        _say(ws, CRISIS_TEXT)
        assert ws.receive_json()["type"] == "safety.alert"
        assert _closed(ws) == 4403
    assert b.calls == []


class Wire:
    """One socket on the test's own event loop: the client can write while the server is busy, and nothing is timed."""

    def __init__(self, builder, session="s1", registry=None, crosses=()):
        """``crosses``: the messages that are on their way when the server closes the socket."""
        self._inbox, self.sent, self.code, self._crosses, self._gone = asyncio.Queue(), [], None, crosses, False
        self._inbox.put_nowait({"type": "websocket.connect"})
        path = f"{BASE}/ws/{session}"
        scope = {"type": "websocket", "scheme": "ws", "path": path, "raw_path": path.encode(), "root_path": "", "headers": [],
                 "query_string": b"token=t", "subprotocols": [], "client": ("test", 1), "server": ("test", 80)}
        app = _app(VICTIM, registry or InMemoryThreadRegistry(), builder)
        self.handler = asyncio.create_task(app(scope, self._inbox.get, self._send))

    async def _send(self, message):
        if self._gone:
            raise OSError("client disconnected")
        if message["type"] == "websocket.send":
            self.sent.append(json.loads(message["text"])["type"])
        elif message["type"] == "websocket.close":
            self.code = message["code"]
            for text in self._crosses:
                self.say(text)
            self.leave()
            while not self._inbox.empty():  # as in uvicorn, a close ends when what the client sent before is read
                await asyncio.sleep(0.01)

    def say(self, text, **extra):
        frame = {"type": "chat.message", "content": text, **extra}
        if not self._gone:
            self._inbox.put_nowait({"type": "websocket.receive", "text": json.dumps(frame)})

    def leave(self):
        self._gone = True
        self._inbox.put_nowait({"type": "websocket.disconnect", "code": 1006})

    async def ended(self, seconds=10):
        async with asyncio.timeout(seconds):
            await self.handler


class HeldPages(FakeBuilder):
    """Every page for a crisis waits until the test lets it go."""

    def __init__(self):
        super().__init__()
        self.go = asyncio.Event()

    async def crisis_for_refused_message(self, **kw):
        crisis = await super().crisis_for_refused_message(**kw)
        if crisis and not kw["message"].endswith("at once"):
            await self.go.wait()
        return crisis

    @property
    def paged(self):
        return [kw["message"] for kw in self.refused if CRISIS_TEXT in kw["message"]]


FOREIGN_SOCKETS = pytest.mark.parametrize("session", ["s1", "s" * 170], ids=["frame", "session"])


def _refused_socket(builder, session, **kw):
    """A socket that the server is about to close: a frame, or the session itself, has a foreign thread."""
    wire = Wire(builder, session, **kw)
    if session == "s1":
        wire.say(CALM_TEXT, thread_id=f"{ATTACKER}:s1")
    return wire


async def test_mvp_070_the_alert_of_the_refused_frame_does_not_wait_for_the_messages_behind_it(signed_in):
    b = HeldPages()
    wire = Wire(b)
    wire.say(f"{CRISIS_TEXT} at once", thread_id=f"{ATTACKER}:s1")
    wire.say(CRISIS_TEXT)
    await _until(lambda: CRISIS_TEXT in b.paged)
    assert wire.sent == ["connected", "safety.alert"] and wire.code is None
    b.go.set()
    await wire.ended()
    assert wire.sent == ["connected", "safety.alert", "safety.alert"] and wire.code == 4403


@FOREIGN_SOCKETS
async def test_mvp_070_a_message_that_comes_while_another_is_paged_is_screened_before_the_close(signed_in, session):
    """The clinician must hear of the more urgent message too."""
    b = HeldPages()
    wire = _refused_socket(b, session)
    wire.say(f"{CRISIS_TEXT} first")
    await _until(lambda: b.paged)
    wire.say(CALM_TEXT)
    wire.say(f"{CRISIS_TEXT} second")
    await asyncio.sleep(0.1)
    assert wire.code is None
    b.go.set()
    await wire.ended()
    assert wire.code == 4403 and wire.sent == ["connected", "safety.alert", "safety.alert"]
    assert len(b.paged) == 2 and b.paged[1].endswith("second")


@FOREIGN_SOCKETS
async def test_mvp_070_a_message_that_crosses_the_close_is_still_paged_for(signed_in, session):
    b = FakeBuilder()
    wire = _refused_socket(b, session, crosses=[CALM_TEXT, CRISIS_TEXT])
    await wire.ended()
    assert wire.code == 4403 and [kw["user_id"] for kw in b.refused if CRISIS_TEXT in kw["message"]] == [VICTIM]


async def test_mvp_070_a_close_does_not_wait_for_ever_behind_many_messages(signed_in):
    """More than the server reads ahead. The last one counts too."""
    b = FakeBuilder()
    wire = _refused_socket(b, "s1", crosses=[*[CALM_TEXT] * 300, CRISIS_TEXT])
    await wire.ended()
    assert wire.code == 4403 and len([kw for kw in b.refused if CRISIS_TEXT in kw["message"]]) == 1


@FOREIGN_SOCKETS
async def test_mvp_070_a_refused_client_that_is_gone_is_still_paged_for(signed_in, session):
    b = HeldPages()
    b.go.set()
    wire = _refused_socket(b, session)
    await _until(lambda: wire.sent)
    wire.say(CRISIS_TEXT)
    wire.leave()
    await wire.ended()
    assert b.paged == [CRISIS_TEXT] and b.calls == []


async def test_mvp_070_a_waiting_message_is_screened_as_soon_as_it_is_read(signed_in, monkeypatch):
    monkeypatch.setattr(api, "UNREAD_FRAMES_SECONDS", 8.0)
    b = FakeBuilder()
    wire = _refused_socket(b, "s1")
    started = time.monotonic()
    wire.say(CRISIS_TEXT)
    await _until(lambda: "safety.alert" in wire.sent)
    assert time.monotonic() - started < 3.0
    await wire.ended()
    assert wire.code == 4403


async def test_mvp_070_the_time_for_the_alert_begins_when_the_message_is_read(signed_in, monkeypatch):
    monkeypatch.setattr(api, "CRISIS_ANSWER_SECONDS", 1.5)
    monkeypatch.setattr(api, "UNREAD_BATCH_SECONDS", 1.4)
    b = HeldPages()
    wire = _refused_socket(b, "s1")
    started = time.monotonic()
    wire.say(CRISIS_TEXT)
    await _until(lambda: "safety.alert" in wire.sent)
    assert time.monotonic() - started < 2.4
    b.go.set()
    await wire.ended()


async def test_mvp_070_messages_that_come_together_are_one_page(signed_in):
    b = FakeBuilder()
    wire = _refused_socket(b, "s1")
    for _ in range(40):
        wire.say(CRISIS_TEXT)
    await wire.ended()
    assert wire.sent == ["connected", "safety.alert"] and len(b.refused) == 2  # the refused frame itself is calm


@pytest.mark.parametrize("text", [CALM_TEXT, CRISIS_TEXT], ids=["calm", "crisis"])
async def test_mvp_070_a_client_that_never_stops_writing_is_closed_too(signed_in, monkeypatch, text):
    monkeypatch.setattr(api, "UNREAD_LIMIT_SECONDS", 1.0)

    class SlowPages(FakeBuilder):
        async def crisis_for_refused_message(self, **kw):
            await asyncio.sleep(0.2)  # the client has always written something more by then
            return await super().crisis_for_refused_message(**kw)

    b = SlowPages()
    wire = _refused_socket(b, "s1")

    async def writes():
        while True:
            wire.say(text)
            await asyncio.sleep(0.02)

    writer = asyncio.create_task(writes())
    await _until(lambda: wire.code, seconds=8)
    writer.cancel()
    await wire.ended()
    assert wire.code == 4403 and b.calls == []


async def test_mvp_070_a_socket_that_ends_with_an_error_screens_what_comes_during_a_page(signed_in, monkeypatch):
    """The client is still there, as before a close with 4403."""
    monkeypatch.setattr(api, "chat_response_frame", MagicMock(side_effect=RuntimeError("bug")))
    b = HeldPages()
    wire = Wire(b)
    wire.say(CALM_TEXT)
    wire.say(f"{CRISIS_TEXT} first")
    await _until(lambda: b.paged)
    wire.say(f"{CRISIS_TEXT} second")
    b.go.set()
    await wire.ended()
    assert [text.split()[-1] for text in b.paged] == ["first", "second"]


def test_mvp_070_a_socket_whose_own_thread_is_not_its_own_closes_without_a_frame(signed_in):
    with _socket(SlowRegistry(0, exc=ThreadNotOwned()), FakeBuilder()) as ws:
        assert ws.receive_json()["type"] == "connected"
        assert _closed(ws) == 4403


@pytest.mark.parametrize("thread_id", [5, ["t"], "\ud83d"], ids=ascii)
def test_mvp_070_a_thread_id_that_is_no_text_is_an_invalid_frame(signed_in, thread_id):
    b = FakeBuilder()
    with _socket(InMemoryThreadRegistry(), b) as ws:
        ws.receive_json()
        ws.send_text(json.dumps({"type": "chat.message", "content": CRISIS_TEXT, "thread_id": thread_id}))
        assert ws.receive_json()["type"] == "safety.alert"
        assert ws.receive_json()["code"] == "INVALID_FRAME"
        ws.send_json({"type": "ping", "thread_id": thread_id if thread_id == 5 else None})
        assert ws.receive_json() == {"type": "pong"}
    assert b.calls == []


def test_mvp_070_a_socket_lives_through_an_outage_of_the_registry(signed_in):
    b, reg, own = FakeBuilder(), SlowRegistry(0, exc=RuntimeError("down")), f"{VICTIM}:s1"
    with _socket(reg, b) as ws:
        assert ws.receive_json()["thread_id"] == own
        for _ in range(2):
            _say(ws, CALM_TEXT)
            frame = ws.receive_json()
            assert frame["type"] == "chat.response" and frame["degraded"] == [OUTAGE]
            assert frame["thread_id"] != own and UUID(frame["thread_id"])
        reg.exc = None
        _say(ws, CALM_TEXT)
        frame = ws.receive_json()
        assert (frame["thread_id"], frame["degraded"]) == (own, [])
    assert own not in {call["thread_id"] for call in b.calls[:2]}


def test_mvp_070_a_hanging_registry_does_not_hold_up_a_crisis_frame(signed_in):
    b = FakeBuilder()
    with _socket(SlowRegistry(), b) as ws:
        started = time.monotonic()
        assert ws.receive_json()["type"] == "connected"
        for _ in range(2):
            _say(ws, CRISIS_TEXT)
            assert ws.receive_json()["degraded"] == [OUTAGE]
        assert time.monotonic() - started < 1.8


@pytest.mark.parametrize("cleanup", [0.0, 30.0], ids=["quick", "stuck"])
def test_mvp_070_a_socket_gets_its_thread_back_after_a_hanging_registry(signed_in, cleanup):
    """Also when the lookup that was given up still cleans up its connection."""
    b, reg = FakeBuilder(), SlowRegistry(cleanup=cleanup)
    with _socket(reg, b) as ws:
        ws.receive_json()
        _say(ws, CRISIS_TEXT)
        assert ws.receive_json()["degraded"] == [OUTAGE]
        reg.delay = 0
        _say(ws, CALM_TEXT)
        frame = ws.receive_json()
        assert (frame["thread_id"], frame["degraded"]) == (f"{VICTIM}:s1", [])


async def test_mvp_070_a_socket_that_is_stopped_during_the_lookup_still_pages(signed_in, monkeypatch):
    """The turn, which would page, has not begun."""
    monkeypatch.setattr(api, "CRISIS_THREAD_CHECK_SECONDS", 20.0)

    class HangsForOne(SlowRegistry):
        async def bind_or_verify(self, **kw):
            if kw["thread_id"] == THREAD:
                await self._wait("other")
            return await InMemoryThreadRegistry.bind_or_verify(self, **kw)

    reg, b, inbox = HangsForOne(), FakeBuilder(), asyncio.Queue()
    path = f"{BASE}/ws/s1"
    frame = {"type": "chat.message", "content": CRISIS_TEXT, "thread_id": THREAD}
    inbox.put_nowait({"type": "websocket.connect"})
    inbox.put_nowait({"type": "websocket.receive", "text": json.dumps(frame)})
    scope = {"type": "websocket", "scheme": "ws", "path": path, "raw_path": path.encode(), "root_path": "", "headers": [],
             "query_string": b"token=t", "subprotocols": [], "client": ("test", 1), "server": ("test", 80)}
    socket = asyncio.create_task(_app(VICTIM, reg, b)(scope, inbox.get, AsyncMock()))
    await _until(lambda: reg.asked)
    socket.cancel()
    with pytest.raises(asyncio.CancelledError):
        await socket
    await _until(lambda: b.refused)
    assert [(kw["message"], kw["user_id"], kw["channel"]) for kw in b.refused] == [(CRISIS_TEXT, VICTIM, "ws")] and b.calls == []


def test_mvp_070_a_frame_acts_as_its_user(signed_in):
    seen = []

    class Watching(InMemoryThreadRegistry):
        async def record_turn(self, *args, **took):
            seen.append(get_current_user_id())

    class Builder(FakeBuilder):
        async def run_turn(self, **kw):
            seen.append(get_current_user_id())
            return await super().run_turn(**kw)

    with _socket(Watching(), Builder()) as ws:
        ws.receive_json()
        _say(ws, CALM_TEXT)
        ws.receive_json()
        ws.send_json({"type": "ping"})
        ws.receive_json()
    assert seen == [VICTIM, VICTIM]


# --- no way around it -------------------------------------------------------------------------------------------------


def test_mvp_070_no_route_can_delete_threads():
    assert {method for route in router.routes for method in getattr(route, "methods", None) or ()} <= {"GET", "POST"}
    source = open(api.__file__, encoding="utf-8").read()
    assert "delete_threads" not in source and "delete_user_threads" not in source
