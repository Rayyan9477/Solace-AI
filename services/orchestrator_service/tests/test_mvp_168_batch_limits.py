"""MVP-168 / MVP-296: /batch caps size and concurrency and never returns exception text."""
from __future__ import annotations

import asyncio
import time
from unittest.mock import AsyncMock, MagicMock
from uuid import uuid4

import httpx
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from structlog.testing import capture_logs

from services.orchestrator_service.src import api
from services.orchestrator_service.src.api import router
from services.orchestrator_service.src.infrastructure.thread_registry import InMemoryThreadRegistry
from services.orchestrator_service.src.langgraph import crisis_screen as cs
from services.orchestrator_service.src.langgraph.graph_builder import CrisisInfo, TurnResult
from services.orchestrator_service.src.response.safety_copy import SAFE_FALLBACK_TEXT
from services.orchestrator_service.tests.conftest import token_ok
from solace_clinical.phrases import load_phrase_set
from solace_infrastructure.runtime import ServiceRuntimeSpec
from solace_infrastructure.runtime import http as runtime_http
from solace_security.auth import AuthenticationResult, TokenType
from solace_security.middleware import AuthenticatedUser, get_current_user

USER = "8a3f0d4e-0000-4000-8000-000000000001"
OTHER = "9b4e1f5a-0000-4000-8000-000000000009"
THREAD = "11111111-0000-4000-8000-000000000001"
BASE = "/api/v1/orchestrator"
CALM = "hello there friend"
# Crisis texts by their index in the shared phrase set: 0 is CRITICAL, 10 is HIGH.
CRITICAL, HIGH = (load_phrase_set().positive[index].text for index in (0, 10))
SECRET = "SELECT secret FROM internal_table -- password=hunter2"

pytestmark = pytest.mark.timeout(30, func_only=True)


@pytest.fixture(scope="module", autouse=True)
def warm_lexicon():
    cs.warm_up()
    assert [cs.screen_local(text).level.value for text in (CALM, HIGH, CRITICAL)] == ["NONE", "HIGH", "CRITICAL"]


class FakeBuilder:
    """``held`` keeps every turn open until it is set. Pages never fail."""

    def __init__(self, fail_on=None, held=None):
        self.active = self.peak = 0
        self.fail_on, self.held = fail_on, held
        self.calls, self.refused = [], []

    async def run_turn(self, **kw):
        self.calls.append(kw)
        self.active += 1
        self.peak = max(self.peak, self.active)
        try:
            await (self.held.wait() if self.held else asyncio.sleep(0.05))
        finally:
            self.active -= 1
        if kw["message"] == self.fail_on:
            raise RuntimeError(SECRET)
        return TurnResult(response_text=f"to {kw['message']}", crisis=None, degraded=[], agents=[], turn_id=kw["turn_id"],
                          safety_flags={}, crisis_watch_until=None)

    async def crisis_for_refused_message(self, **kw):
        self.refused.append(kw)
        level = cs.screen_local(kw["message"]).level.value
        if level == "NONE":
            return None
        return CrisisInfo(level=level, categories=[], resources=[{"name": "r", "contact": "c", "kind": "phone"}],
                          resources_version="t")

    @property
    def order(self):
        return [kw["message"] for kw in self.calls]


class FakeWriter:
    def __init__(self):
        self.written = []

    async def record_turn(self, **kw):
        await asyncio.sleep(0.01 * (3 - len(self.written)))  # writes that run side by side end in another order
        self.written.append((kw["user_text"], kw["assistant_text"], kw["thread_id"], str(kw["turn_id"])))


def _app(builder, registry=None, writer=None):
    app = FastAPI()
    app.include_router(router, prefix=BASE)
    app.state.graph_builder, app.state.thread_registry = builder, registry or InMemoryThreadRegistry()
    app.state.memory_writer = writer
    app.dependency_overrides[get_current_user] = lambda: AuthenticatedUser(user_id=USER, token_type=TokenType.ACCESS)
    runtime_http.install_exception_handlers(app, ServiceRuntimeSpec(service_name="orchestrator-service", environment="test", edge=True))
    return app


def _batch(builder, items, **app):
    return TestClient(_app(builder, **app)).post(f"{BASE}/batch", json=items)


def _http(app):
    return httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://edge", timeout=60)


async def _until(true, seconds=5.0):
    async with asyncio.timeout(seconds):
        while not true():
            await asyncio.sleep(0.01)


def _said(*texts):
    return [{"message": text} for text in texts]


# --- the size -------------------------------------------------------------------------------------------------------


def test_mvp_168_more_than_ten_items_is_rejected():
    b = FakeBuilder()
    r = _batch(b, _said(*(f"m{i}" for i in range(11))))
    assert r.status_code == 422 and r.json()["error"]["code"] == "VALIDATION_ERROR" and b.calls == []


def test_mvp_168_a_batch_that_is_too_large_is_screened_and_paged_once():
    b = FakeBuilder()
    r = _batch(b, _said(*[CALM] * 9, HIGH, CRITICAL))
    assert r.status_code == 422 and r.json()["crisis"]["level"] == "CRITICAL" and b.calls == []
    assert [(kw["message"], kw["user_id"]) for kw in b.refused] == [(CRITICAL, USER)]


def test_mvp_168_the_api_document_names_the_limit_and_the_error_of_an_item():
    document = _app(FakeBuilder()).openapi()
    post = document["paths"][f"{BASE}/batch"]["post"]
    assert post["requestBody"]["content"]["application/json"]["schema"]["maxItems"] == 10
    answers = post["responses"]["200"]["content"]["application/json"]["schema"]["items"]["anyOf"]
    [refused] = [ref["$ref"].rsplit("/", 1)[1] for ref in answers if "ChatMessageResponse" not in ref["$ref"]]
    schema = document["components"]["schemas"][refused]
    assert schema["required"] == ["error"] and set(schema["properties"]) == {"error", "crisis"}


# --- two at a time --------------------------------------------------------------------------------------------------


def test_mvp_168_concurrency_is_at_most_two():
    b = FakeBuilder()
    r = _batch(b, _said(*(f"m{i}" for i in range(10))))
    assert r.status_code == 200 and b.peak == 2
    assert [item["response"] for item in r.json()] == [f"to m{i}" for i in range(10)]


def test_mvp_168_the_most_urgent_items_start_first_and_the_answers_keep_their_order():
    b = FakeBuilder()
    texts = ["m0", "m1", HIGH, "m3", "m4", CRITICAL]
    r = _batch(b, _said(*texts))
    assert b.order == [CRITICAL, HIGH, "m0", "m1", "m3", "m4"]
    assert [item["response"] for item in r.json()] == [f"to {text}" for text in texts]


async def test_mvp_168_a_client_that_leaves_is_paged_for_the_items_that_did_not_start():
    b = FakeBuilder(held=asyncio.Event())
    async with _http(_app(b)) as client:
        request = asyncio.create_task(client.post(f"{BASE}/batch", json=_said(CALM, HIGH, CRITICAL, CRITICAL, HIGH)))
        await _until(lambda: len(b.calls) == 2)
        request.cancel()
        with pytest.raises(asyncio.CancelledError):
            await request
        await _until(lambda: b.refused)
        await asyncio.sleep(0.05)
    # The turns that ran page for themselves; the rest is one page, for its most urgent message.
    assert b.order == [CRITICAL, CRITICAL] and [kw["message"] for kw in b.refused] == [HIGH]
    assert b.active == 0


async def test_mvp_168_a_foreign_item_that_was_paged_is_not_paged_again_when_the_client_leaves():
    b = FakeBuilder(held=asyncio.Event())
    items = [{"message": CRITICAL, "thread_id": THREAD}, *_said(CALM, CRITICAL, CRITICAL, HIGH)]
    async with _http(_app(b, await _foreign())) as client:
        request = asyncio.create_task(client.post(f"{BASE}/batch", json=items))
        await _until(lambda: b.refused and len(b.calls) == 2)
        request.cancel()
        with pytest.raises(asyncio.CancelledError):
            await request
        await _until(lambda: len(b.refused) == 2)
        await asyncio.sleep(0.05)
    # The foreign one by its refusal; then the most urgent of its own that has no turn yet.
    assert [kw["message"] for kw in b.refused] == [CRITICAL, HIGH]


@pytest.mark.parametrize("during", ["screens", "lookups"])
async def test_mvp_168_a_client_that_leaves_before_the_first_turn_is_paged_for(monkeypatch, during):
    b, reached = FakeBuilder(), asyncio.Event()

    class Hangs(InMemoryThreadRegistry):
        async def bind_or_verify(self, **kw):
            if during == "lookups":
                reached.set()
                await asyncio.sleep(60)
            return await super().bind_or_verify(**kw)

    screen, loop = api.screen_local, asyncio.get_running_loop()

    def slow(text):
        if during == "screens":
            loop.call_soon_threadsafe(reached.set)
            time.sleep(0.2)
        return screen(text)
    monkeypatch.setattr(api, "screen_local", slow)
    monkeypatch.setattr(api, "CRISIS_THREAD_CHECK_SECONDS", 30.0)
    async with _http(_app(b, Hangs())) as client:
        request = asyncio.create_task(client.post(f"{BASE}/batch", json=_said(CALM, CRITICAL)))
        await reached.wait()
        request.cancel()
        with pytest.raises(asyncio.CancelledError):
            await request
        await _until(lambda: b.refused)
    assert b.calls == [] and [kw["message"] for kw in b.refused] == [CRITICAL]


# --- an item that fails ---------------------------------------------------------------------------------------------


def test_mvp_296_failed_item_has_no_exception_text():
    r = _batch(FakeBuilder(fail_on="m1"), _said("m0", "m1"))
    assert r.status_code == 200 and r.json()[1]["degraded"] == ["internal_error"]
    assert r.json()[0]["response"] == "to m0" and r.json()[0]["degraded"] == []
    assert "hunter2" not in r.text and "SELECT" not in r.text


def test_mvp_296_a_failed_crisis_item_is_paged_and_gets_the_resources():
    b = FakeBuilder(fail_on=CRITICAL)
    [calm, crisis] = _batch(b, _said(CALM, CRITICAL)).json()
    assert calm["crisis"] is None and crisis["degraded"] == ["internal_error"] and crisis["crisis"]["level"] == "CRITICAL"
    assert [(kw["message"], str(kw["turn_id"])) for kw in b.refused] == [(CRITICAL, crisis["turn_id"])]


def test_mvp_296_the_log_of_a_failed_item_names_the_item_and_the_type_only():
    with capture_logs() as logs:
        [_, item] = _batch(FakeBuilder(fail_on=CRITICAL), _said(CALM, CRITICAL)).json()
    [failed] = [log for log in logs if log["event"] == "chat_batch_item_failed"]
    assert failed == {"event": "chat_batch_item_failed", "log_level": "error", "item": 1, "error_type": "RuntimeError",
                      "turn_id": item["turn_id"]}
    assert not any("exc_info" in log or "hunter2" in repr(log) or CRITICAL in repr(log) for log in logs)


# --- an item whose thread is another user's ---------------------------------------------------------------------------


async def _foreign(delay=0.0):
    """A registry in which ``THREAD`` belongs to another user. It notes its lookups; each takes ``delay`` seconds."""
    class Registry(InMemoryThreadRegistry):
        ended = 0

        async def bind_or_verify(self, **kw):
            await asyncio.sleep(delay)
            try:
                return await super().bind_or_verify(**kw)
            finally:
                self.ended += 1
    registry = Registry()
    await registry.bind_or_verify(thread_id=THREAD, user_id=OTHER, session_id="s", channel="rest")
    registry.ended = 0
    return registry


@pytest.mark.parametrize("named", [THREAD, f"{OTHER}:s", "t-1"], ids=["bound", "prefix", "malformed"])
async def test_mvp_168_an_item_with_a_foreign_thread_gets_its_own_error_and_the_others_are_answered(named):
    b = FakeBuilder()
    async with _http(_app(b, await _foreign())) as client:
        r = await client.post(f"{BASE}/batch", json=[*_said("m0"), {"message": CALM, "thread_id": named}, *_said("m2")])
    first, refused, last = r.json()
    assert r.status_code == 200 and b.order == ["m0", "m2"]
    assert (first["response"], last["response"]) == ("to m0", "to m2")
    assert set(refused) == {"error"} and set(refused["error"]) == {"code", "message", "request_id"}
    assert refused["error"]["code"] == "THREAD_NOT_FOUND" and OTHER not in r.text


async def test_mvp_168_a_foreign_crisis_item_is_paged_at_once_and_shows_its_crisis():
    """It does not wait for a slot: more urgent turns hold both."""
    b = FakeBuilder(held=asyncio.Event())
    items = [*_said(CRITICAL, CRITICAL, "m2"), {"message": HIGH, "thread_id": THREAD, "session_id": "s-9"}]
    async with _http(_app(b, await _foreign())) as client:
        request = asyncio.create_task(client.post(f"{BASE}/batch", json=items))
        await _until(lambda: b.refused)
        assert not request.done() and b.order == [CRITICAL, CRITICAL]
        b.held.set()
        refused = (await request).json()[3]
    assert set(refused) == {"error", "crisis"} and refused["crisis"]["level"] == "HIGH"
    assert [(kw["message"], kw["session_id"], kw["user_id"]) for kw in b.refused] == [(HIGH, "s-9", USER)]


async def test_mvp_168_every_thread_is_checked_before_the_first_turn():
    registry, seen = await _foreign(delay=0.05), []

    class Watching(FakeBuilder):
        async def run_turn(self, **kw):
            seen.append(registry.ended)
            return await super().run_turn(**kw)
    items = [{"message": f"m{i}", "thread_id": str(uuid4())} for i in range(9)] + [{"message": CALM, "thread_id": THREAD}]
    async with _http(_app(Watching(), registry)) as client:
        r = await client.post(f"{BASE}/batch", json=items)
    assert seen == [10] * 9 and "error" in r.json()[9]


async def test_mvp_168_a_hanging_page_of_a_foreign_item_holds_the_batch_only_for_its_time_limit(monkeypatch):
    monkeypatch.setattr(api, "CRISIS_ANSWER_SECONDS", 0.5)
    back = asyncio.Event()

    class HangingPage(FakeBuilder):
        async def crisis_for_refused_message(self, **kw):
            await back.wait()
            return await super().crisis_for_refused_message(**kw)
    b = HangingPage()
    async with _http(_app(b, await _foreign())) as client:
        started = time.monotonic()
        r = await client.post(f"{BASE}/batch", json=[*_said(CALM), {"message": CRITICAL, "thread_id": THREAD}])
        elapsed = time.monotonic() - started
        assert r.json()[1]["crisis"]["level"] == "CRITICAL" and b.refused == [] and elapsed < 2.0
        back.set()
        await _until(lambda: b.refused)


# --- memory ---------------------------------------------------------------------------------------------------------


async def test_mvp_168_every_turn_of_a_batch_is_written_to_memory_and_a_refused_item_is_not():
    """In the order of the request, although the crisis had the first turn."""
    b, writer = FakeBuilder(fail_on="m1"), FakeWriter()
    texts = ("m0", "m1", HIGH)
    async with _http(_app(b, await _foreign(), writer)) as client:
        r = await client.post(f"{BASE}/batch", json=[*_said(*texts), {"message": CALM, "thread_id": THREAD}])
        await _until(lambda: not api._memory_writes)
    assert b.order[0] == HIGH
    assert writer.written == [(text, item["response"], item["thread_id"], item["turn_id"])
                              for text, item in zip(texts, r.json()[:3], strict=True)]


async def test_mvp_168_the_batch_does_not_wait_for_a_memory_that_hangs():
    class Hangs(FakeWriter):
        async def record_turn(self, **kw):
            self.written.append(kw["user_text"])
            await asyncio.Event().wait()
    writer = Hangs()
    async with _http(_app(FakeBuilder(), writer=writer)) as client:
        async with asyncio.timeout(5):
            r = await client.post(f"{BASE}/batch", json=_said("m0", "m1"))
        await _until(lambda: writer.written)
    assert [item["response"] for item in r.json()] == ["to m0", "to m1"] and writer.written == ["m0"]
    for write in list(api._memory_writes):
        write.cancel()


# --- a user who is gone while messages of the batch still wait --------------------------------------------------------


@pytest.fixture
def manager(monkeypatch):
    manager = MagicMock(validate_access_token_async=AsyncMock(return_value=token_ok(USER)))
    monkeypatch.setattr("solace_security.middleware._get_jwt_manager", lambda: manager)
    return manager


@pytest.mark.parametrize("answer", [AuthenticationResult.fail("TOKEN_REVOKED", "revoked"), token_ok(USER, cns={"ok": False}),
                                    RuntimeError("synthetic")], ids=["revoked", "consent_withdrawn", "check_fails"])
async def test_mvp_168_a_message_that_waited_gets_no_turn_when_its_user_may_not_chat_any_more(manager, answer):
    """Its turn would write the thread of a user again whose erasure is already reported (WS-11.18)."""
    class Leaving(FakeBuilder):
        async def run_turn(self, **kw):
            manager.validate_access_token_async.side_effect = [answer] * 9
            return await super().run_turn(**kw)

    b, writer = Leaving(), FakeWriter()
    with capture_logs() as logs:
        async with _http(_app(b, writer=writer)) as client:
            r = await client.post(f"{BASE}/batch", json=_said("m0", "m1", "m2", "m3"), headers={"Authorization": "Bearer t"})
            await _until(lambda: not api._memory_writes)
    assert b.order == ["m0", "m1"] and [kw["message"] for kw in b.refused] == ["m2", "m3"]  # screened all the same
    assert [item["degraded"] for item in r.json()] == [[], [], ["auth_expired"], ["auth_expired"]]
    assert [item["response"] for item in r.json()][2:] == [SAFE_FALLBACK_TEXT] * 2
    assert sorted(text for text, *_ in writer.written) == ["m0", "m1"] and "synthetic" not in str(logs)


def test_mvp_168_a_message_that_waited_runs_when_its_user_may_still_chat(manager):
    b = FakeBuilder()
    r = TestClient(_app(b)).post(f"{BASE}/batch", json=_said("m0", "m1", "m2"), headers={"Authorization": "Bearer t"})
    assert b.order == ["m0", "m1", "m2"] and all(item["degraded"] == [] for item in r.json())
    manager.validate_access_token_async.assert_awaited_once_with("t")  # the first two have not waited


def test_mvp_168_a_crisis_message_that_waited_keeps_its_turn(manager):
    """Its page and its reply come first. It waits for 3 s at most."""
    manager.validate_access_token_async.return_value = AuthenticationResult.fail("TOKEN_REVOKED", "revoked")
    b = FakeBuilder()
    TestClient(_app(b)).post(f"{BASE}/batch", json=_said(HIGH, HIGH, HIGH), headers={"Authorization": "Bearer t"})
    assert b.order == [HIGH] * 3
