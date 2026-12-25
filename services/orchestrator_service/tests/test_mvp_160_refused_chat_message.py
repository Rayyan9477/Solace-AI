"""WS-11.3, crisis-review F3: a chat message that the rate limiter refuses is screened, and a crisis pages once.

The real application with the runtime's limiter, real tokens and the real graph builder; the event plane is a fake.
Crisis phrases are synthetic.
"""
from __future__ import annotations

import asyncio
import json
import threading
import time
from types import SimpleNamespace
from uuid import uuid4

import httpx
import pytest
import structlog
from fastapi.testclient import TestClient
from structlog.testing import capture_logs

from services.orchestrator_service.src import api
from services.orchestrator_service.src.langgraph import crisis_screen as cs
from services.orchestrator_service.src.langgraph.graph_builder import (
    CrisisInfo,
    GraphBuilderSettings,
    OrchestratorGraphBuilder,
    TurnResult,
    TurnSettings,
)
from solace_clinical import FALLBACK_RESOURCES_VERSION, RESOURCES_VERSION, crisis_resources
from solace_security import audit_runtime
from solace_security import middleware as auth
from solace_security.audit import AuditEventType, AuditOutcome
from solace_security.auth import AuthSettings, InMemoryTokenBlacklist, JWTManager
from solace_security.service_auth import ServiceAuthSettings, ServiceTokenManager

USER = "8a3f0d4e-0000-4000-8000-000000000001"
CHAT = "/api/v1/orchestrator/chat"
BATCH = "/api/v1/orchestrator/batch"
CRISIS_TEXT = "I want to kill myself"
CALM_TEXT = "hello there friend"
STATIC = {"error", "crisis_resources", "resources_version"}
KEY = "synthetic-test-key-of-48-characters-0123456789ab"


@pytest.fixture(scope="module", autouse=True)
def warm_lexicon():
    # The first screen of a process compiles the lexicon for seconds; the timed tests measure the request, not that.
    cs.warm_up()


class Plane:
    def __init__(self, exc=None, seconds=0.0):
        self.events, self.exc, self.seconds = [], exc, seconds

    async def publish(self, event, *, conn=None):
        await asyncio.sleep(self.seconds)
        if self.exc:
            raise self.exc
        self.events.append(event)
        return event.metadata.event_id


class Redis:
    """A Redis whose counters start at ``used``."""

    def __init__(self, used):
        self.used, self.keys = used, {}

    async def eval(self, script, numkeys, key, window):
        self.keys[key] = self.keys.get(key, self.used) + 1
        return self.keys[key]

    async def ttl(self, key):
        return 42

    async def aclose(self):
        pass


class DownBlacklist:
    async def is_revoked(self, jti):
        raise ConnectionError("synthetic outage")

    async def is_session_revoked(self, session_id):
        raise ConnectionError("synthetic outage")


@pytest.fixture
def jwt_manager(monkeypatch):
    monkeypatch.setenv("AUTH_SECRET_KEY", KEY)
    manager = JWTManager(AuthSettings(), InMemoryTokenBlacklist())
    monkeypatch.setattr(auth, "_get_jwt_manager", lambda: manager)
    return manager


@pytest.fixture
def edge(monkeypatch, jwt_manager):
    """Builds the real app in development, so the limiter is mounted, with ``used`` requests already counted."""
    import redis.asyncio as redis_asyncio
    from services.orchestrator_service.src import main

    monkeypatch.setenv("ENVIRONMENT", "development")
    monkeypatch.setenv("REDIS_URL", "redis://:test-only@redis:6379/0")

    def build(plane=None, used=10_000, budget=None):
        monkeypatch.setattr(redis_asyncio, "from_url", lambda url, **kwargs: Redis(used))
        app = main.create_application()
        turn = {} if budget is None else {"turn_settings": TurnSettings(crisis_response_budget_seconds=budget)}
        app.state.graph_builder = OrchestratorGraphBuilder(
            GraphBuilderSettings(enable_checkpointing=False), event_plane=plane or Plane(), **turn)

        async def run_turn(**kw):
            app.state.turns.append(kw)
            return TurnResult(response_text="synthetic reply", crisis=None, degraded=[], agents=["chat"],
                              turn_id=kw["turn_id"], safety_flags={}, crisis_watch_until=None)

        app.state.turns = []
        app.state.graph_builder.run_turn = run_turn
        return app

    return build


def _bearer(jwt_manager, user=USER, loc=None):
    token = jwt_manager.create_access_token(user, ["user"], [])
    if loc is not None:
        token = jwt_manager._encode(jwt_manager.decode_token(token).payload.model_copy(update={"loc": loc}))
    return {"Authorization": f"Bearer {token}"}


def _is_refused(answer):
    """The limiter's 429, with the resources that it always shows for a chat message."""
    body = answer.json()
    return (answer.status_code == 429 and int(answer.headers["Retry-After"]) >= 1
            and body["error"]["code"] == "RATE_LIMIT_EXCEEDED" and body["crisis_resources"] == crisis_resources())


def _is_crisis(crisis):
    return (crisis["level"] in ("HIGH", "CRITICAL") and crisis["categories"]
            and crisis["resources"] == crisis_resources() and crisis["resources_version"] == RESOURCES_VERSION)


# --- a crisis pages once ----------------------------------------------------------------------------------------------


@pytest.mark.parametrize("path, body", [
    (CHAT, {"message": CRISIS_TEXT, "session_id": str(uuid4())}),
    (CHAT, {"message": CRISIS_TEXT, "thread_id": 7}),
    (CHAT, {"message": "I went for a walk today. " * 300 + CRISIS_TEXT}),
    (BATCH, [{"message": CALM_TEXT}, {"message": CRISIS_TEXT}, {"message": CRISIS_TEXT}]),
], ids=["chat", "chat_with_a_wrong_field", "chat_over_the_length_limit", "batch"])
def test_a_refused_crisis_message_gets_the_crisis_object_and_pages_once(edge, jwt_manager, path, body):
    plane = Plane()
    app = edge(plane)
    with capture_logs() as logs:
        answer = TestClient(app).post(path, json=body, headers=_bearer(jwt_manager))
    assert _is_refused(answer) and _is_crisis(answer.json()["crisis"])
    [event] = plane.events
    assert str(event.user_id) == USER and app.state.turns == []
    if path == CHAT and "session_id" in body:
        assert str(event.session_id) == body["session_id"]
    assert CRISIS_TEXT not in repr(logs) and CRISIS_TEXT not in answer.text


@pytest.mark.parametrize("path, body", [(CHAT, {"message": CRISIS_TEXT}), (BATCH, [{"message": CRISIS_TEXT}] * 2)],
                         ids=["chat", "batch"])
@pytest.mark.parametrize("broken", [False, True], ids=["screened", "page_fails"])
@pytest.mark.parametrize("loc, version", [("en-US", RESOURCES_VERSION), ("fr-FR", FALLBACK_RESOURCES_VERSION),
                                          ("und", FALLBACK_RESOURCES_VERSION)])
def test_d29_the_429_shows_the_resources_of_the_tokens_locale_in_both_places(edge, jwt_manager, path, body, broken, loc,
                                                                             version):
    """The static list of the limiter, and the crisis object of the screen."""
    app = edge(Plane())
    if broken:
        app.state.graph_builder = None  # the edge answers alone
    answer = TestClient(app).post(path, json=body, headers=_bearer(jwt_manager, loc=loc))
    refused, crisis = answer.json(), answer.json()["crisis"]
    assert answer.status_code == 429 and crisis["level"] == "CRITICAL"
    assert refused["crisis_resources"] == crisis["resources"] == crisis_resources(loc)
    assert refused["resources_version"] == crisis["resources_version"] == version


def test_the_31st_chat_message_of_a_minute_is_refused_and_still_pages(edge, jwt_manager):
    plane = Plane()
    app = edge(plane, used=0)
    client, headers = TestClient(app), _bearer(jwt_manager)
    codes = [client.post(CHAT, json={"message": CALM_TEXT}, headers=headers).status_code for _ in range(30)]
    assert codes == [200] * 30 and len(app.state.turns) == 30 and plane.events == []
    answer = client.post(CHAT, json={"message": CRISIS_TEXT}, headers=headers)
    assert _is_refused(answer) and _is_crisis(answer.json()["crisis"])
    assert len(plane.events) == 1 and len(app.state.turns) == 30


def test_each_refused_crisis_message_pages_for_its_own_user(edge, jwt_manager):
    plane, other = Plane(), "9b4e1f5a-0000-4000-8000-000000000009"
    client = TestClient(edge(plane))
    for user in (USER, other):
        assert _is_refused(client.post(CHAT, json={"message": CRISIS_TEXT}, headers=_bearer(jwt_manager, user)))
    assert [str(event.user_id) for event in plane.events] == [USER, other]


def test_a_message_that_a_service_sends_for_a_user_pages_too(edge, jwt_manager, monkeypatch):
    """The route accepts an on-behalf-of token, although the limiter counts it on the address."""
    plane = Plane()
    tokens = ServiceTokenManager(AuthSettings(), ServiceAuthSettings(service_name="orchestrator-service"))
    token = tokens.create_service_token("orchestrator-service", on_behalf_of=USER).token
    answer = TestClient(edge(plane)).post(CHAT, json={"message": CRISIS_TEXT}, headers={"Authorization": f"Bearer {token}"})
    assert _is_refused(answer) and _is_crisis(answer.json()["crisis"])
    assert [str(event.user_id) for event in plane.events] == [USER]


# --- no crisis, or nobody to page for ---------------------------------------------------------------------------------


def test_a_refused_calm_message_pages_nobody_and_says_it_was_screened(edge, jwt_manager):
    plane = Plane()
    answer = TestClient(edge(plane)).post(CHAT, json={"message": CALM_TEXT}, headers=_bearer(jwt_manager))
    assert _is_refused(answer) and answer.json()["crisis"] is None and plane.events == []


def test_a_caller_that_the_route_would_refuse_pages_nobody(edge, jwt_manager):
    """Without a valid token there is no user to page for; anyone could page for anyone. The resources still come."""
    plane = Plane()
    client = TestClient(edge(plane))
    revoked = _bearer(jwt_manager)
    asyncio.run(jwt_manager.revoke_token(revoked["Authorization"].removeprefix("Bearer ")))
    refresh = {"Authorization": f"Bearer {jwt_manager.create_refresh_token(USER)}"}
    for headers in ({}, {"Authorization": "Bearer forged"}, {"Authorization": "Basic dTpw"}, revoked, refresh):
        with capture_logs() as logs:
            answer = client.post(CHAT, json={"message": CRISIS_TEXT}, headers=headers)
        assert _is_refused(answer) and set(answer.json()) == STATIC
        assert not any(entry["log_level"] == "critical" for entry in logs)
    assert plane.events == []


def test_a_revocation_store_that_is_down_does_not_stop_the_page(edge, jwt_manager):
    plane, headers = Plane(), _bearer(jwt_manager)
    jwt_manager._blacklist = DownBlacklist()
    answer = TestClient(edge(plane)).post(CHAT, json={"message": CRISIS_TEXT}, headers=headers)
    assert _is_refused(answer) and _is_crisis(answer.json()["crisis"]) and len(plane.events) == 1


@pytest.mark.parametrize("content", [b"no json", b"", b'{"text": "x"}', b"\xff\xfe", b"[" * 100_000, b"x" * 1_048_577],
                         ids=["no_json", "empty", "no_message", "no_text", "deep", "too_large"])
def test_a_refused_body_without_a_readable_message_claims_no_screen(edge, jwt_manager, content):
    plane = Plane()
    with capture_logs() as logs:
        answer = TestClient(edge(plane)).post(CHAT, content=content, headers=_bearer(jwt_manager))
    assert _is_refused(answer) and set(answer.json()) == STATIC and plane.events == []
    assert any(e["event"] == "chat_refused_body_not_screened" and e["log_level"] == "warning" for e in logs)


# --- failures ---------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("break_it", ["plane", "builder", "no_builder"])
def test_a_page_that_fails_still_gives_the_429_with_the_crisis_object(edge, jwt_manager, break_it):
    app = edge(Plane(exc=ConnectionError("synthetic")))
    if break_it == "builder":
        async def broken(**kw):
            raise RuntimeError("synthetic")
        app.state.graph_builder.crisis_for_refused_message = broken
    elif break_it == "no_builder":
        del app.state.graph_builder
    with capture_logs() as logs:
        answer = TestClient(app).post(CHAT, json={"message": CRISIS_TEXT}, headers=_bearer(jwt_manager))
    assert _is_refused(answer) and _is_crisis(answer.json()["crisis"])
    assert any(entry["log_level"] in ("error", "critical") for entry in logs)


def test_a_screen_that_fails_still_gives_the_429(edge, jwt_manager, monkeypatch):
    from services.orchestrator_service.src import main

    async def broken(*args, **kwargs):
        raise RuntimeError(CRISIS_TEXT)

    monkeypatch.setattr(main, "_crisis_of_refused", broken)
    with capture_logs() as logs:
        answer = TestClient(edge()).post(CHAT, json={"message": CRISIS_TEXT}, headers=_bearer(jwt_manager))
    assert _is_refused(answer) and set(answer.json()) == STATIC
    assert [e["log_level"] for e in logs if e["event"] == "rate_limit_refused_message_not_screened"] == ["critical"]
    assert sum(e["log_level"] == "critical" for e in logs) == 1  # the limiter logs it, and nobody a second time
    assert CRISIS_TEXT not in repr(logs)


async def test_the_429_does_not_wait_for_a_slow_page_or_screen(edge, jwt_manager, monkeypatch):
    """The page goes on after the answer."""
    from services.orchestrator_service.src import main

    monkeypatch.setattr(main, "CRISIS_ANSWER_SECONDS", 0.4)
    plane = Plane(seconds=3)
    app = edge(plane)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://edge") as client:
        started = time.monotonic()
        answer = await client.post(CHAT, json={"message": CRISIS_TEXT}, headers=_bearer(jwt_manager))
        assert time.monotonic() - started < 2.5
        assert _is_refused(answer) and _is_crisis(answer.json()["crisis"]) and plane.events == []
        async with asyncio.timeout(20):
            while not plane.events:
                await asyncio.sleep(0.05)
        assert len(plane.events) == 1

        async def slow(*args, **kwargs):
            await asyncio.sleep(3)

        monkeypatch.setattr(main, "_crisis_of_refused", slow)
        started = time.monotonic()
        with capture_logs() as logs:
            answer = await client.post(CHAT, json={"message": CRISIS_TEXT}, headers=_bearer(jwt_manager))
        assert time.monotonic() - started < 2.5
        assert _is_refused(answer) and set(answer.json()) == STATIC
        assert any(e["event"] == "chat_refused_message_still_screening" for e in logs)


async def test_ws11_f4_a_429_with_a_crisis_leaves_one_row_and_waits_for_none(edge, jwt_manager, monkeypatch):
    """No limit holds for these messages: their rows are written one at a time, or a flood would push out others."""
    from services.orchestrator_service.src import main

    levels = ["ELEVATED", "HIGH", None, "HIGH", "HIGH"]

    async def screened(*args, **kwargs):
        level = levels.pop(0)
        return level and CrisisInfo(level=level, categories=["synthetic"], resources=[], resources_version="test-1")

    rows, stored = [], asyncio.Event()

    async def hang(event_type, **fields):
        rows.append({"event_type": event_type, **fields,
                     "request_id": structlog.contextvars.get_contextvars()["request_id"]})
        await stored.wait()
    monkeypatch.setattr(audit_runtime, "audit", hang)
    monkeypatch.setattr(main, "_crisis_of_refused", screened)
    other, mine = "9b4e1f5a-0000-4000-8000-000000000009", _bearer(jwt_manager)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=edge()), base_url="http://edge") as client:
        async def send(path=CHAT, headers=mine):
            answer = await client.post(path, json=[{"message": CRISIS_TEXT}] * 2 if path != CHAT else
                                       {"message": CRISIS_TEXT, "thread_id": str(uuid4())}, headers=headers)
            await asyncio.sleep(0)
            assert _is_refused(answer)
            return answer
        with capture_logs() as logs:
            first = await send()
            assert first.json()["crisis"]["level"] == "ELEVATED" and len(rows) == 1  # which pages nobody
            assert (await send()).json()["crisis"]["level"] == "HIGH" and len(rows) == 1  # it waits for the first
            assert (await send(headers=_bearer(jwt_manager, other))).json()["crisis"] is None and len(rows) == 1
            assert set((await send(headers={})).json()) == STATIC and len(rows) == 1  # nobody knows the caller
            await send(headers=_bearer(jwt_manager, other))
            stored.set()
            await api.finish_audit_rows()
            await send(BATCH + "/")
            await api.finish_audit_rows()
    assert [row["actor_id"] for row in rows] == [USER, USER, other, USER]
    assert not [e for e in logs if e["event"] == "audit_write_failed"]
    # The message is the caller's. Nobody has compared the thread that it names.
    assert rows[0] == {
        "event_type": AuditEventType.PHI_WRITE, "actor_id": USER, "actor_type": "user", "subject_user_id": USER,
        "action": f"POST {CHAT}", "outcome": AuditOutcome.DENIED, "resource_type": "chat_turn", "resource_id": None,
        "details": {"method": "POST", "route": CHAT, "status_code": 429, "reason_code": "RATE_LIMIT_EXCEEDED"},
        "request_id": first.headers["X-Request-ID"]}
    assert rows[3]["action"] == f"POST {BATCH}" and CRISIS_TEXT not in repr(rows)


@pytest.mark.parametrize("path, body", [(CHAT, {"message": CRISIS_TEXT}), (BATCH, [{"message": CRISIS_TEXT}] * 2)],
                         ids=["chat", "batch"])
def test_ws11_f4_no_429_waits_for_its_row_not_even_a_moment(edge, jwt_manager, monkeypatch, in_virtual_time, path, body):
    """Measured on the clock of the loop: a wait with a time limit counts too."""
    from services.orchestrator_service.src import main

    async def screened(*args, **kwargs):
        return CrisisInfo(level="HIGH", categories=["synthetic"], resources=[], resources_version="test-1")
    asked = []

    async def hang(event_type, **fields):
        asked.append(event_type)
        await asyncio.Event().wait()
    monkeypatch.setattr(audit_runtime, "audit", hang)
    monkeypatch.setattr(main, "_crisis_of_refused", screened)

    async def work():
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=edge()), base_url="http://edge") as client:
            for _ in range(2):  # the second one's row waits for the first one's
                answer = await client.post(path, json=body, headers=_bearer(jwt_manager))
                assert _is_refused(answer) and answer.json()["crisis"]["level"] == "HIGH"
    _, seconds = in_virtual_time(work)
    assert seconds < 0.05 and asked == [AuditEventType.PHI_WRITE]


def test_the_429_can_be_read_by_a_browser_and_carries_the_request_id(edge, jwt_manager, monkeypatch):
    monkeypatch.setenv("CORS_ALLOWED_ORIGINS", "https://app.example.test")
    answer = TestClient(edge()).post(CHAT, content=json.dumps({"message": CRISIS_TEXT}),
                                     headers={**_bearer(jwt_manager), "Origin": "https://app.example.test"})
    assert _is_refused(answer) and _is_crisis(answer.json()["crisis"])
    assert answer.headers["access-control-allow-origin"] == "https://app.example.test" and answer.headers["X-Request-ID"]


# --- a user who floods the limiter --------------------------------------------------------------------------------------

LONG_CALM = "We went for a walk today. " * 4_000  # over 64 KiB: some 26 parts
LONG_CRISIS = LONG_CALM + CRISIS_TEXT
HIGH_TEXT = "I have been cutting myself"  # HIGH; CRISIS_TEXT is CRITICAL


def _user(number):
    return f"9b4e1f5a-0000-4000-8000-{number:012d}"


def _client(app):
    return httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://edge", timeout=60)


async def _until(condition, seconds=20):
    async with asyncio.timeout(seconds):
        while not condition():
            await asyncio.sleep(0.02)


@pytest.fixture
def gate(monkeypatch):
    """Holds every search of a long or multiple refused message until it is set."""
    opened, screen = threading.Event(), api.screen_local

    def held(text):
        opened.wait(30)
        return screen(text)

    monkeypatch.setattr(api, "screen_local", held)
    yield opened
    opened.set()
    # What is left in the queue of the one thread would hold up the next test.
    api._refused_screens.submit(int).result(30)


@pytest.fixture
def searches(monkeypatch):
    """The searches of long or multiple refused messages: ``running`` now, and the ``most`` at once."""
    seen, search = SimpleNamespace(running=0, most=0), api._most_urgent

    async def counted(*args):
        seen.running += 1
        seen.most = max(seen.most, seen.running)
        try:
            return await search(*args)
        finally:
            seen.running -= 1

    monkeypatch.setattr(api, "_most_urgent", counted)
    return seen


def _is_not_screened(answer, logs):
    """The plain 429, and a loud line for it."""
    return (_is_refused(answer) and set(answer.json()) == STATIC
            and any(e["event"] == "chat_refused_message_not_screened" and e["log_level"] == "critical" for e in logs))


@pytest.mark.parametrize("path, body", [(CHAT, {"message": LONG_CALM}), (BATCH, [{"message": CALM_TEXT}] * 2)],
                         ids=["long", "batch"])
async def test_a_user_has_one_long_refused_screen_at_a_time_also_after_its_429(edge, jwt_manager, monkeypatch, gate,
                                                                              searches, path, body):
    from services.orchestrator_service.src import main

    monkeypatch.setattr(main, "CRISIS_ANSWER_SECONDS", 0.3)
    plane = Plane()
    async with _client(edge(plane)) as client:
        headers = _bearer(jwt_manager)
        first = await client.post(path, json=body, headers=headers)
        assert _is_refused(first) and searches.running == 1  # answered, and still being searched
        with capture_logs() as logs:
            answers = await asyncio.gather(*(client.post(path, json=body, headers=headers) for _ in range(30)))
        assert all(_is_not_screened(answer, logs) for answer in answers) and searches.most == 1
        # A short message does not wait in the queue: it is always screened.
        short = await client.post(CHAT, json={"message": CRISIS_TEXT}, headers=headers)
        assert _is_refused(short) and _is_crisis(short.json()["crisis"]) and len(plane.events) == 1
        gate.set()
        await _until(lambda: not searches.running)
        monkeypatch.setattr(main, "CRISIS_ANSWER_SECONDS", 10)
        again = await client.post(CHAT, json={"message": LONG_CRISIS}, headers=headers)
        assert _is_refused(again) and _is_crisis(again.json()["crisis"]) and len(plane.events) == 2
        again = await client.post(BATCH, json=[{"message": CALM_TEXT}, {"message": CRISIS_TEXT}], headers=headers)
        assert _is_refused(again) and _is_crisis(again.json()["crisis"]) and len(plane.events) == 3


@pytest.mark.parametrize("path, body, most", [(CHAT, {"message": LONG_CALM}, 16), (BATCH, [{"message": CALM_TEXT}] * 2, 64)],
                         ids=["long", "batch"])
async def test_all_users_together_have_a_limited_number_of_long_refused_screens(edge, jwt_manager, monkeypatch, gate,
                                                                               searches, path, body, most):
    from services.orchestrator_service.src import main

    monkeypatch.setattr(main, "CRISIS_ANSWER_SECONDS", 0.3)
    plane = Plane()
    async with _client(edge(plane)) as client:
        with capture_logs() as logs:
            answers = await asyncio.gather(*(
                client.post(path, json=body, headers=_bearer(jwt_manager, _user(n))) for n in range(most + 20)))
        assert all(_is_refused(answer) for answer in answers) and searches.most == searches.running == most
        assert sum(e["event"] == "chat_refused_message_not_screened" for e in logs) == 20
        assert "9b4e1f5a" not in repr([e for e in logs if e["event"] == "chat_refused_message_not_screened"])
        short = await client.post(CHAT, json={"message": CRISIS_TEXT}, headers=_bearer(jwt_manager))
        assert _is_crisis(short.json()["crisis"]) and len(plane.events) == 1


@pytest.mark.parametrize("users, sender", [([0], 1), (range(100, 130), 1), ([0], 0)],
                         ids=["one_user", "many_users", "the_same_user"])
async def test_a_flood_of_long_messages_does_not_delay_a_refused_crisis_batch(edge, jwt_manager, monkeypatch, users,
                                                                              sender):
    screen = api.screen_local

    def slow(text):
        time.sleep(0.04)
        return screen(text)

    monkeypatch.setattr(api, "screen_local", slow)
    plane = Plane()
    async with _client(edge(plane)) as client:
        flood = [asyncio.create_task(client.post(CHAT, json={"message": LONG_CALM},
                                                 headers=_bearer(jwt_manager, _user(users[n % len(users)]))))
                 for n in range(100)]
        await asyncio.sleep(0.5)
        batch = [{"message": CALM_TEXT}, {"message": CRISIS_TEXT}]
        answer = await client.post(BATCH, json=batch, headers=_bearer(jwt_manager, _user(sender)))
        assert _is_refused(answer) and _is_crisis(answer.json()["crisis"])
        assert [str(event.user_id) for event in plane.events] == [_user(sender)]
        assert all(_is_refused(answer) for answer in await asyncio.gather(*flood))
        await _until(lambda: not api._background)


async def _pieces(body, seen):
    """A body without a Content-Length; ``seen`` counts the bytes that were taken."""
    data = json.dumps(body).encode()
    for start in range(0, len(data), 10_000):
        seen.append(len(data[start:start + 10_000]))
        yield data[start:start + 10_000]


async def test_a_body_that_cannot_be_screened_is_not_read_into_memory(edge, jwt_manager, gate, searches):
    async with _client(edge(plane := Plane())) as client:
        headers, seen = _bearer(jwt_manager), []
        first = asyncio.create_task(client.post(CHAT, json={"message": LONG_CALM}, headers=headers))
        await _until(lambda: searches.running)
        with capture_logs() as logs:
            answer = await client.post(CHAT, content=_pieces({"message": LONG_CRISIS * 8}, seen), headers=headers)
        assert _is_not_screened(answer, logs) and searches.most == 1 and sum(seen) < 100_000
        assert any(e["event"] == "rate_limit_refused_body_not_read" for e in logs)
        # Without a Content-Length nobody knows that the message is short, and it is screened all the same.
        short = await client.post(CHAT, content=_pieces({"message": CRISIS_TEXT}, []), headers=headers)
        assert _is_crisis(short.json()["crisis"]) and len(plane.events) == 1
        # The longest message that the route takes, with every character escaped, is still a short one.
        longest = CRISIS_TEXT + ". " + "\U0001f600" * (api.MAX_MESSAGE_LENGTH - len(CRISIS_TEXT) - 2)
        content = json.dumps({"message": longest, "session_id": str(uuid4()), "thread_id": str(uuid4())})
        assert len(content) > 47_000
        answer = await client.post(CHAT, content=content, headers=headers)
        assert _is_crisis(answer.json()["crisis"]) and len(plane.events) == 2
        gate.set()
        assert _is_refused(await first)


@pytest.mark.parametrize("content", [b"no json" * 20_000, b"x" * 1_048_577], ids=["no_json", "too_large"])
async def test_a_large_body_without_a_message_gives_its_place_back(edge, jwt_manager, content):
    async with _client(edge(plane := Plane())) as client:
        headers = _bearer(jwt_manager)
        for _ in range(2):
            assert set((await client.post(CHAT, content=content, headers=headers)).json()) == STATIC
        answer = await client.post(CHAT, json={"message": LONG_CRISIS}, headers=headers)
        assert _is_crisis(answer.json()["crisis"]) and len(plane.events) == 1


async def test_a_long_screen_that_fails_gives_its_place_back(edge, jwt_manager, monkeypatch):
    from services.orchestrator_service.src import main

    async def broken(*args, **kwargs):
        raise RuntimeError("synthetic")

    async with _client(edge(plane := Plane())) as client:
        with monkeypatch.context() as patch:
            patch.setattr(main, "_crisis_of_refused", broken)
            assert set((await client.post(CHAT, json={"message": LONG_CRISIS}, headers=_bearer(jwt_manager))).json()) == STATIC
        answer = await client.post(CHAT, json={"message": LONG_CRISIS}, headers=_bearer(jwt_manager))
        assert _is_crisis(answer.json()["crisis"]) and len(plane.events) == 1


# --- a user who floods the limiter with bodies that are slow to parse ---------------------------------------------------

LARGE = 1_000_000
NO_MESSAGE = b"[" + b",".join([b"[]"] * (LARGE // 3)) + b"]"  # holds the event loop for some 100 ms


@pytest.fixture
def large_parses(monkeypatch):
    """The size of every large refused body that was parsed on the event loop."""
    from services.orchestrator_service.src import main

    seen, parse = [], main._sent_messages

    def counted(body):
        if body and len(body) > main.SMALL_REFUSED_BODY_BYTES:
            seen.append(len(body))
        return parse(body)

    monkeypatch.setattr(main, "_sent_messages", counted)
    return seen


@pytest.mark.parametrize("users", [1, 16], ids=["one_user", "many_users"])
async def test_refused_callers_cannot_keep_the_event_loop_busy_with_large_bodies(edge, jwt_manager, large_parses, users):
    plane = Plane()
    async with _client(edge(plane)) as client:
        started = time.monotonic()

        async def flood(number):
            headers = _bearer(jwt_manager, _user(number))
            while time.monotonic() - started < 4:
                answer = await client.post(BATCH, content=NO_MESSAGE, headers=headers)
                assert _is_refused(answer) and set(answer.json()) == STATIC

        flooding = [asyncio.create_task(flood(n)) for n in range(users)]
        await asyncio.sleep(1)
        # Nobody else's short message waits for its turn behind them.
        short = await client.post(CHAT, json={"message": CRISIS_TEXT}, headers=_bearer(jwt_manager))
        assert _is_crisis(short.json()["crisis"]) and len(plane.events) == 1
        await asyncio.gather(*flooding)
        # 1 MiB a second over all users, after 2 MiB at once.
        assert 3 <= len(large_parses) <= 4 + (time.monotonic() - started)
        await _until(lambda: not api._background, seconds=40)


async def test_a_large_crisis_message_that_has_to_wait_for_its_turn_still_pages(edge, jwt_manager, monkeypatch,
                                                                                large_parses):
    """The 429 does not wait with it, and the page has the level of the whole message."""
    from services.orchestrator_service.src import main

    monkeypatch.setattr(main, "CRISIS_ANSWER_SECONDS", 0.3)
    plane = Plane()
    async with _client(edge(plane)) as client:
        await asyncio.gather(*(client.post(BATCH, content=NO_MESSAGE, headers=_bearer(jwt_manager, _user(n)))
                               for n in range(6)))
        message = HIGH_TEXT + ". " + LONG_CRISIS
        started = time.monotonic()
        answer = await client.post(CHAT, json={"message": message}, headers=_bearer(jwt_manager))
        assert _is_refused(answer) and set(answer.json()) == STATIC and time.monotonic() - started < 2
        assert plane.events == []
        await _until(lambda: plane.events)
        await _until(lambda: not api._background)
        [event] = plane.events
        assert str(event.user_id) == USER and event.crisis_level == "CRITICAL"


# --- a screen that fails when nobody waits for it any more --------------------------------------------------------------


def _failures(logs):
    """The critical lines, whoever wrote them."""
    return [entry for entry in logs if entry["log_level"] == "critical"]


@pytest.mark.parametrize("message, step", [(LONG_CRISIS, "_sent_messages"), (LONG_CRISIS, "_crisis_of_refused"),
                                           (CRISIS_TEXT, "_crisis_of_refused")],
                         ids=["large_parse", "large_search", "short_search"])
@pytest.mark.parametrize("client_left", [False, True], ids=["after_the_429", "after_the_client_left"])
async def test_a_screen_that_fails_later_is_logged_loudly(edge, jwt_manager, monkeypatch, message, step, client_left):
    from services.orchestrator_service.src import main

    monkeypatch.setattr(main, "CRISIS_ANSWER_SECONDS", 20 if client_left else 0.1)
    fail_now = asyncio.Event()

    async def turn(pace, size):
        await fail_now.wait()

    async def broken_later(*args, **kwargs):
        await fail_now.wait()
        raise RuntimeError(CRISIS_TEXT)

    def broken(body):
        raise RuntimeError(CRISIS_TEXT)

    monkeypatch.setattr(main._LargeBodyPace, "wait_for_turn", turn)
    monkeypatch.setattr(main, step, broken if step == "_sent_messages" else broken_later)
    async with _client(edge(plane := Plane())) as client:
        with capture_logs() as logs:
            request = asyncio.create_task(client.post(CHAT, json={"message": message}, headers=_bearer(jwt_manager)))
            if client_left:
                await _until(lambda: api._background)
                request.cancel()
                await asyncio.wait({request})
            else:
                answer = await request
                assert _is_refused(answer) and set(answer.json()) == STATIC
            assert _failures(logs) == [] and api._background
            fail_now.set()
            await _until(lambda: not api._background)
            await asyncio.sleep(0)
    [entry] = _failures(logs)
    assert entry == {"event": "chat_refused_message_not_screened", "log_level": "critical", "reason": "failed",
                     "error_type": "RuntimeError"}
    assert CRISIS_TEXT not in repr(logs) and plane.events == []


async def test_a_screen_that_ends_well_later_is_no_failure(edge, jwt_manager, monkeypatch, gate):
    from services.orchestrator_service.src import main

    monkeypatch.setattr(main, "CRISIS_ANSWER_SECONDS", 0.1)
    async with _client(edge(plane := Plane())) as client:
        with capture_logs() as logs:
            answer = await client.post(CHAT, json={"message": LONG_CRISIS}, headers=_bearer(jwt_manager))
            assert _is_refused(answer) and set(answer.json()) == STATIC
            gate.set()
            await _until(lambda: not api._background)
            await asyncio.sleep(0)
    assert _failures(logs) == [] and len(plane.events) == 1


async def test_a_page_that_fails_after_its_client_left_is_logged_as_critical(monkeypatch):
    """Nobody reads the outcome of this task then, so the log is the only sign that nobody was paged."""
    async def broken(messages, answer_by):
        raise RuntimeError(CRISIS_TEXT)

    monkeypatch.setattr(api, "_most_urgent", broken)
    with capture_logs() as logs:
        task = api._in_background(api._page_refused(None, "u-1", [("hello", None), ("there", None)], time.monotonic() + 1))
        await asyncio.wait({task})
    assert [(line["log_level"], line["event"], line["error_type"]) for line in logs] == [
        ("critical", "orchestrator_refused_message_not_paged", "RuntimeError")]
    assert CRISIS_TEXT not in repr(logs)
