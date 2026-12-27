"""WS-11.F5: whoever is paged for a refused message that was not screened finds its user in the audit trail.

The log lines name nobody, so each of them has a row. The real application with the runtime's limiter and real tokens; only
the write to PostgreSQL is replaced (``Store``), and no crisis lexicon is loaded. The rows on a real PostgreSQL, and the
query of the runbook, are in ``tests/realinfra/orchestrator-graph-crisis``.
"""
# ruff: noqa: F811 - the fixtures of another test module are imported, and are arguments here
from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from structlog.testing import capture_logs

from services.orchestrator_service.src import api, main
from services.orchestrator_service.tests.conftest import token_ok
from services.orchestrator_service.tests.test_mvp_160_refused_chat_message import (  # noqa: F401 - two are fixtures
    BATCH,
    CALM_TEXT,
    CHAT,
    CRISIS_TEXT,
    STATIC,
    USER,
    _bearer,
    _client,
    _is_refused,
    _until,
    edge,
    jwt_manager,
)
from services.orchestrator_service.tests.test_ws11_f4_audit_rows import Store
from services.orchestrator_service.tests.ws_wire import (
    BASE,
    FakeBuilder,
    Wire,
    make_app,
    stub_screen,
)
from solace_infrastructure.runtime import ServiceRuntimeSpec
from solace_infrastructure.runtime import http as runtime_http
from solace_security import audit_runtime, rate_limit
from solace_security.auth import TokenType
from solace_security.middleware import AuthenticatedUser, get_current_user

OTHER = "9b4e1f5a-0000-4000-8000-000000000009"
LONG = {"message": "We went for a walk today. " * 4_000 + CRISIS_TEXT}  # over 64 KiB
TWO = [{"message": CALM_TEXT}, {"message": CRISIS_TEXT}]
LINES = {"chat_refused_message_not_screened", "rate_limit_refused_message_not_screened",
         "chat_refused_messages_left_at_stop", "orchestrator_refused_message_not_paged"}

pytestmark = [pytest.mark.asyncio, pytest.mark.timeout(60, func_only=True)]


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


@pytest.fixture
def no_place(monkeypatch):
    monkeypatch.setattr(main._ScreenPlaces, "take", lambda self, user_id: None)


@pytest.fixture
def broken_screen(monkeypatch):
    async def broken(*args, **kwargs):
        raise RuntimeError(CRISIS_TEXT)
    monkeypatch.setattr(main, "_crisis_of_refused", broken)


@pytest.fixture
def hanging_screen(monkeypatch):
    """The search of every message hangs until the event is set."""
    ended = asyncio.Event()

    async def hang(messages, answer_by=0.0):
        await ended.wait()
    monkeypatch.setattr(api, "_most_urgent", hang)
    monkeypatch.setattr(main, "CRISIS_ANSWER_SECONDS", 0.1)
    return ended


async def _send(app, manager, path=CHAT, body=None, user=USER, **more):
    async with _client(app) as client:
        return await client.post(path, **({"json": body} if body is not None else more), headers=_bearer(manager, user))


async def _post_json(app, path, content, headers):
    async with _client(app) as client:
        return await client.post(path, content=content, headers={**headers, "Content-Type": "application/json"})


def _named(logs):
    """The lines for which somebody is paged. None of them says whose message it was."""
    found = [entry for entry in logs if entry["event"] in LINES]
    assert USER not in repr(found) and OTHER not in repr(found) and CRISIS_TEXT not in repr(logs)
    return [entry["event"] for entry in found]


def _is_of(row, user, reason, status_code=429, count=1, action=f"POST {CHAT}"):
    assert (row.actor_id, row.actor_type, row.subject_user_id) == (user, "user", user)
    assert (row.event_type, row.outcome, row.resource_type, row.resource_id) == ("phi_write", "failure", "chat_turn", None)
    method, route = action.split()
    # And nothing else: no text, no length.
    status = {} if status_code is None else {"status_code": status_code}
    assert row.details == {"method": method, "route": route, "reason_code": reason, "count": count, **status}
    assert row.action == action
    return True


# --- a 429 whose message was not screened -----------------------------------------------------------------------------


@pytest.mark.parametrize("path, body", [(CHAT, LONG), (BATCH, TWO)], ids=["before it is read", "after it is read"])
async def test_a_message_without_a_place_leaves_one_row_with_its_user(edge, jwt_manager, store, no_place, path, body):
    with capture_logs() as logs:
        answer = await _send(edge(), jwt_manager, path, body)
    assert _is_refused(answer) and set(answer.json()) == STATIC
    assert _named(logs) == ["chat_refused_message_not_screened"]
    await api.finish_audit_rows()
    row = await store.row()
    assert _is_of(row, USER, "not_screened_no_place", action=f"POST {path}")
    assert row.request_id == answer.headers["X-Request-ID"]


async def test_a_screen_that_fails_before_the_429_leaves_one_row(edge, jwt_manager, store, broken_screen):
    """The limiter writes the line then."""
    with capture_logs() as logs:
        answer = await _send(edge(), jwt_manager, CHAT, {"message": CRISIS_TEXT})
    assert _is_refused(answer) and _named(logs) == ["rate_limit_refused_message_not_screened"]
    await api.finish_audit_rows()
    row = await store.row()
    assert _is_of(row, USER, "not_screened_failed") and row.request_id == answer.headers["X-Request-ID"]


@pytest.mark.parametrize("client_left", [False, True])
async def test_a_screen_that_fails_after_the_429_leaves_one_row(edge, jwt_manager, store, monkeypatch, client_left):
    fail_now = asyncio.Event()

    async def broken_later(*args, **kwargs):
        await fail_now.wait()
        raise RuntimeError(CRISIS_TEXT)
    monkeypatch.setattr(main, "CRISIS_ANSWER_SECONDS", 20 if client_left else 0.1)
    monkeypatch.setattr(main, "_crisis_of_refused", broken_later)
    with capture_logs() as logs:
        request = asyncio.create_task(_send(edge(), jwt_manager, CHAT, {"message": CRISIS_TEXT}))
        if client_left:
            await _until(lambda: api._background)
            request.cancel()
            await asyncio.wait({request})
        else:
            assert _is_refused(await request)
        assert await store.rows() == [] and _named(logs) == []
        fail_now.set()
        await _until(lambda: not api._background)
        await asyncio.sleep(0)
        await api.finish_audit_rows()
        assert _is_of(await store.row(), USER, "not_screened_failed")
    assert _named(logs) == ["chat_refused_message_not_screened"]


async def test_a_search_that_fails_has_one_row_for_its_two_lines(edge, jwt_manager, store, monkeypatch):
    async def broken(*args):
        raise RuntimeError(CRISIS_TEXT)
    monkeypatch.setattr(api, "_most_urgent", broken)
    with capture_logs() as logs:
        assert _is_refused(await _send(edge(), jwt_manager, BATCH, TWO))
    assert _named(logs) == ["orchestrator_refused_message_not_paged", "rate_limit_refused_message_not_screened"]
    await api.finish_audit_rows()  # also what would wait for the end of the minute
    assert _is_of(await store.row(), USER, "not_screened_failed", None, action=f"POST {BATCH}")


async def test_a_429_that_the_limiter_sends_without_its_screen_leaves_a_row(edge, jwt_manager, store, monkeypatch):
    """The body does not come: the limiter gives up on the whole of it."""
    monkeypatch.setattr(rate_limit, "_REFUSED_HOOK_SECONDS", 0.2)

    async def stuck():
        yield b"{"
        await asyncio.sleep(30)
    with capture_logs() as logs:
        assert _is_refused(await _send(edge(), jwt_manager, content=stuck()))
    assert _named(logs) == ["rate_limit_refused_message_not_screened"]
    assert _is_of(await store.row(), USER, "not_screened_failed")


async def test_a_body_in_which_no_message_is_found_leaves_a_row_unless_it_is_empty(edge, jwt_manager, store):
    app = edge()
    for content in (b"no json", b"x" * 1_048_577):
        assert set((await _send(app, jwt_manager, content=content)).json()) == STATIC
        assert _is_of((await store.rows())[-1], USER, "not_screened_no_message")
        api._missed_rows = api._MissedRows()
    assert set((await _send(app, jwt_manager, content=b"")).json()) == STATIC
    assert len(await store.rows()) == 2


async def test_nobody_is_named_for_a_caller_who_is_not_known(edge, store, no_place, broken_screen):
    with capture_logs() as logs:
        async with _client(edge()) as client:
            for headers in ({}, {"Authorization": "Bearer forged"}):
                assert _is_refused(await client.post(CHAT, json=LONG, headers=headers))
    assert await store.rows() == [] and _named(logs) == []


async def test_a_message_that_was_screened_leaves_no_such_row(edge, jwt_manager, store):
    app = edge()
    app.state.graph_builder = FakeBuilder()
    for body, crisis in (({"message": CALM_TEXT}, False), ({"message": CRISIS_TEXT}, True)):
        assert bool((await _send(app, jwt_manager, CHAT, body)).json()["crisis"]) == crisis
    assert (await store.row()).details["reason_code"] == "RATE_LIMIT_EXCEEDED"


# --- a page that fails ------------------------------------------------------------------------------------------------


class NoPage(FakeBuilder):
    async def crisis_for_refused_message(self, **kw):
        raise RuntimeError(CRISIS_TEXT)


async def test_a_page_that_fails_leaves_a_row_next_to_that_of_the_crisis_that_was_shown(edge, jwt_manager, store):
    app = edge()
    app.state.graph_builder = NoPage()
    with capture_logs() as logs:
        assert (await _send(app, jwt_manager, CHAT, {"message": CRISIS_TEXT})).json()["crisis"]
    assert _named(logs) == ["orchestrator_refused_message_not_paged"]
    rows = {row.details["reason_code"]: row for row in await store.rows()}
    assert set(rows) == {"RATE_LIMIT_EXCEEDED", "not_paged"} and _is_of(rows["not_paged"], USER, "not_paged", None)


def _route_app(builder, user=USER):
    app = make_app(builder)
    app.dependency_overrides[get_current_user] = lambda: AuthenticatedUser(user_id=user, token_type=TokenType.ACCESS)
    runtime_http.install_exception_handlers(
        app, ServiceRuntimeSpec(service_name="orchestrator-service", environment="test", edge=True))
    return app


@pytest.mark.parametrize("path, body, more", [
    (CHAT, {"message": CRISIS_TEXT, "thread_id": 7}, ["VALIDATION_ERROR"]),
    (CHAT, {"message": CRISIS_TEXT, "thread_id": f"{OTHER}:s"}, ["THREAD_NOT_FOUND"]),
    (BATCH, [{"message": CRISIS_TEXT, "thread_id": f"{OTHER}:s"}], ["THREAD_NOT_FOUND"]),
], ids=["422", "404", "batch"])
async def test_the_other_refusals_name_the_user_of_a_page_that_failed_too(store, path, body, more):
    async with _client(_route_app(NoPage())) as client:
        answer = await client.post(path, json=body)
    assert answer.status_code < 500
    rows = await store.rows()
    [row] = [row for row in rows if row.details["reason_code"] == "not_paged"]
    assert _is_of(row, USER, "not_paged", None, action=f"POST {path}") and len(rows) == 1 + len(more)


async def test_a_422_in_which_no_message_is_found_leaves_a_row(store):
    async with _client(_route_app(FakeBuilder())) as client:
        assert (await client.post(CHAT, json={"text": CRISIS_TEXT})).status_code == 422
        assert _is_of(await store.row(), USER, "not_screened_no_message", 422)


@pytest.mark.parametrize("path", [CHAT, BATCH])
@pytest.mark.parametrize("content, status_code", [
    (b'{"message": "' + CRISIS_TEXT.encode() + b'\n"}', 422),  # a raw line break
    (b'[{"message": "She said "' + CRISIS_TEXT.encode() + b'""}]', 422),
    (b'{"message": "caf\xe9 ' + CRISIS_TEXT.encode() + b'"}', 400),
    (b"[" * 200_000, 400),
], ids=["line break", "quote", "not UTF-8", "too deep"])
async def test_a_body_that_is_no_json_leaves_a_row_below_the_limit_too(edge, jwt_manager, store, path, content, status_code):
    """FastAPI refuses it before it asks who sent it."""
    with capture_logs() as logs:
        answer = await _post_json(edge(used=0), path, content, _bearer(jwt_manager))
    assert answer.status_code == status_code and CRISIS_TEXT not in answer.text and CRISIS_TEXT not in repr(logs)
    [line] = [entry for entry in logs if entry["event"] == "chat_refused_body_not_screened"]
    assert line["log_level"] == "warning" and USER not in repr(line)
    row = await store.row()
    assert _is_of(row, USER, "not_screened_no_message", status_code, action=f"POST {path}")
    assert row.request_id == answer.headers["X-Request-ID"]


async def test_a_body_that_is_cut_off_at_the_size_limit_leaves_a_row(edge, jwt_manager, store):
    """Sent without a length, so that the route has begun to read it. The client gets a 413 that the route does not see."""
    async def chunks():
        for _ in range(20):
            yield b"x" * 65_536
    answer = await _post_json(edge(used=0), CHAT, chunks(), _bearer(jwt_manager))
    assert answer.status_code == 413 and _is_of(await store.row(), USER, "not_screened_no_message", None)


async def test_a_body_that_is_no_json_names_nobody_when_no_message_or_no_user_is_known(edge, jwt_manager, store):
    app, broken = edge(used=0), b'{"message": '
    for headers in ({}, {"Authorization": "Bearer forged"}):
        assert (await _post_json(app, CHAT, broken, headers)).status_code == 422
    assert (await _post_json(app, f"{BASE}/sessions", broken, _bearer(jwt_manager))).status_code == 422
    assert await store.rows() == []


async def test_a_socket_whose_text_could_not_be_searched_leaves_a_row(store, monkeypatch):
    async def broken(*args):
        raise RuntimeError(CRISIS_TEXT)
    monkeypatch.setattr(api, "_most_urgent", broken)
    manager = SimpleNamespace(validate_access_token_async=AsyncMock(return_value=token_ok(USER)))
    monkeypatch.setattr("solace_security.middleware._get_jwt_manager", lambda: manager)
    wire = Wire(make_app(FakeBuilder()), "s1")
    wire.say(json.dumps({"type": "chat.message", "content": [CRISIS_TEXT, CALM_TEXT]}))
    with capture_logs() as logs:
        await wire.hear(1)
        await wire.ended()
    assert _named(logs) == ["orchestrator_refused_message_not_paged"]
    row = await store.row()
    assert _is_of(row, USER, "not_screened_failed", None, action=f"WS {BASE}/ws/{{session_id}}")
    assert row.request_id and row.correlation_id


# --- the stop ---------------------------------------------------------------------------------------------------------


async def _stop(monkeypatch):
    monkeypatch.setattr(main, "REFUSED_SCREENS_STOP_SECONDS", 0.05)
    await main._finish_refused_screens()
    await api.finish_audit_rows()  # the closer that runs after it


async def test_a_stop_names_each_user_whose_message_is_left(edge, jwt_manager, store, monkeypatch, hanging_screen):
    app = edge()
    with capture_logs() as logs:
        requests = {user: await _send(app, jwt_manager, BATCH, TWO, user) for user in (USER, OTHER)}
        assert all(map(_is_refused, requests.values())) and store.records == []
        await _stop(monkeypatch)
        rows = await store.rows()
    assert _named(logs) == ["chat_refused_messages_left_at_stop"]
    assert sorted(row.subject_user_id for row in rows) == [USER, OTHER]
    for row in rows:
        assert _is_of(row, row.subject_user_id, "not_screened_stopped", None, action=f"POST {BATCH}")
        assert row.request_id == requests[row.subject_user_id].headers["X-Request-ID"]
    hanging_screen.set()
    await _until(lambda: not api._background)


async def test_a_stop_leaves_one_row_for_a_user_with_several_messages(edge, jwt_manager, store, monkeypatch, hanging_screen):
    monkeypatch.setattr(main._ScreenPlaces, "take", lambda self, user_id: lambda: None)
    app = edge()
    for _ in range(3):
        await _send(app, jwt_manager, BATCH, TWO)
    await _stop(monkeypatch)
    assert _is_of(await store.row(), USER, "not_screened_stopped", None, count=3, action=f"POST {BATCH}")
    hanging_screen.set()
    await _until(lambda: not api._background)


async def test_a_stop_names_the_user_of_a_page_that_is_left(store, monkeypatch):
    """Of a message that a route has refused, after its answer."""
    ended = asyncio.Event()

    class Slow(FakeBuilder):
        async def crisis_for_refused_message(self, **kw):
            await ended.wait()
    monkeypatch.setattr(api, "CRISIS_ANSWER_SECONDS", 0.05)
    async with _client(_route_app(Slow())) as client:
        assert (await client.post(CHAT, json={"message": CRISIS_TEXT, "thread_id": f"{OTHER}:s"})).status_code == 404
    await _stop(monkeypatch)
    [row] = [row for row in await store.rows() if row.details["reason_code"] != "THREAD_NOT_FOUND"]
    assert _is_of(row, USER, "not_screened_stopped", None)
    ended.set()
    await _until(lambda: not api._background)


# In each of the next ones only one task still works on the message. Its place in the code has to know the user.


async def test_a_stop_names_the_user_of_a_large_body_that_waits_for_its_turn(edge, jwt_manager, store, monkeypatch):
    """The normal state in a flood: nothing has looked into the message yet."""
    ended = asyncio.Event()

    async def wait(self, size):
        await ended.wait()
    monkeypatch.setattr(main._LargeBodyPace, "wait_for_turn", wait)
    monkeypatch.setattr(main, "CRISIS_ANSWER_SECONDS", 0.1)
    app = edge()
    app.state.graph_builder = FakeBuilder()  # for the page after the test
    answer = await _send(app, jwt_manager, CHAT, LONG)
    assert _is_refused(answer)
    await _stop(monkeypatch)
    row = await store.row()
    assert _is_of(row, USER, "not_screened_stopped", None) and row.request_id == answer.headers["X-Request-ID"]
    ended.set()
    await _until(lambda: not api._background)


@pytest.mark.parametrize("cut_in", ["the checks of the frame", "the search"])
async def test_a_stop_names_the_user_of_a_socket_that_was_cut_off(store, monkeypatch, hanging_screen, cut_in):
    admitting = asyncio.Event()

    async def admit(self, *, message):
        admitting.set()
        return await asyncio.Event().wait() if cut_in != "the search" else "ok"
    monkeypatch.setattr(api.SocketLimits, "admit", admit)
    manager = SimpleNamespace(validate_access_token_async=AsyncMock(return_value=token_ok(USER)))
    monkeypatch.setattr("solace_security.middleware._get_jwt_manager", lambda: manager)
    wire = Wire(make_app(FakeBuilder()), "s1")
    wire.say(json.dumps({"type": "chat.message", "content": [CRISIS_TEXT, CALM_TEXT]}))
    await wire.hear(1)
    await admitting.wait()
    if cut_in == "the search":
        await _until(lambda: any(task in api._senders for task in api._background))
    wire.handler.cancel()
    await asyncio.wait({wire.handler})
    await _stop(monkeypatch)
    row = await store.row()
    assert _is_of(row, USER, "not_screened_stopped", None, action=f"WS {BASE}/ws/{{session_id}}")
    assert row.request_id and row.correlation_id
    hanging_screen.set()
    await _until(lambda: not api._background)


class NoEnd(FakeBuilder):
    """Its turns do not end."""

    async def run_turn(self, **kw):
        self.turns.append(kw["message"])
        await asyncio.Event().wait()


async def test_a_stop_names_the_user_who_left_a_batch_with_messages_that_waited(store, monkeypatch, hanging_screen):
    builder = NoEnd()
    async with _client(_route_app(builder)) as client:
        request = asyncio.create_task(client.post(BATCH, json=[{"message": CALM_TEXT}] * 4))
        await _until(lambda: len(builder.turns) == 2)  # the other two wait
        request.cancel()
        await asyncio.wait({request})
    await _stop(monkeypatch)
    rows = [row for row in await store.rows() if row.details.get("reason_code") == "not_screened_stopped"]
    assert len(rows) == 1 and _is_of(rows[0], USER, "not_screened_stopped", None, action=f"POST {BATCH}")
    hanging_screen.set()
    await _until(lambda: not api._background)


async def test_a_stop_names_the_user_of_a_batch_turn_that_went_on_after_its_answer(store, monkeypatch):
    """The turn of a crisis message: it is what would have paged."""
    monkeypatch.setattr(api, "CRISIS_ANSWER_SECONDS", 0.1)
    monkeypatch.setattr(api, "BATCH_CRISIS_TURN_SECONDS", 0.0)
    monkeypatch.setattr(api, "BATCH_ANSWER_GRACE_SECONDS", 0.05)
    async with _client(_route_app(NoEnd())) as client:
        answer = await client.post(BATCH, json=[{"message": CRISIS_TEXT}])
    assert answer.status_code == 200 and answer.json()[0]["degraded"] == ["turn_timeout"]
    [turn] = api._background
    await _stop(monkeypatch)
    rows = [row for row in await store.rows() if row.details.get("reason_code") == "not_screened_stopped"]
    assert len(rows) == 1 and _is_of(rows[0], USER, "not_screened_stopped", None, action=f"POST {BATCH}")
    turn.cancel()
    await asyncio.wait({turn})


async def test_a_stop_with_nothing_left_of_a_message_writes_no_row(store, monkeypatch):
    """The clean-up of a socket is no message."""
    await _stop(monkeypatch)
    ended = asyncio.Event()
    task = api._in_background(ended.wait())
    await _stop(monkeypatch)
    assert await store.rows() == []
    ended.set()
    await task


# --- a flood ----------------------------------------------------------------------------------------------------------


def _missed(app, manager, number, user=USER):
    return asyncio.gather(*(_send(app, manager, CHAT, LONG, user) for _ in range(number)))


def _facts(rows):
    return [(row.subject_user_id, row.details["reason_code"], row.details["count"]) for row in rows]


async def test_a_flood_has_the_user_in_the_trail_at_once(edge, jwt_manager, store, no_place):
    app = edge()
    await _missed(app, jwt_manager, 20)
    await _missed(app, jwt_manager, 2, OTHER)
    assert _facts(await store.rows()) == [(USER, "not_screened_no_place", 1), (OTHER, "not_screened_no_place", 1)]


async def test_a_stop_writes_the_count_of_a_flood_that_still_waits(edge, jwt_manager, store, no_place):
    await _missed(edge(), jwt_manager, 20)
    await api.finish_audit_rows()
    assert _facts(await store.rows()) == [(USER, "not_screened_no_place", 1), (USER, "not_screened_no_place", 19)]


async def test_a_row_that_got_no_place_in_the_queue_does_not_hold_back_the_next_one(edge, jwt_manager, store, no_place,
                                                                                   monkeypatch):
    app, rows = edge(), api._RefusedRows(9)
    monkeypatch.setattr(api, "_refused_rows", rows)
    with monkeypatch.context() as full:
        full.setattr(rows, "add", lambda user_id, row, start: rows._lose(row, "QueueFull"))
        await _missed(app, jwt_manager, 1)
    assert await store.rows() == []
    await _missed(app, jwt_manager, 1)
    assert _facts(await store.rows()) == [(USER, "not_screened_no_place", 1)]


# --- a caller without a trail ------------------------------------------------------------------------------------------


@pytest.mark.parametrize("serving", [None, OTHER], ids=["nobody", "somebody else"])
async def test_the_user_is_named_also_when_no_trail_is_theirs(store, monkeypatch, serving):
    """Every entry point sets its trail. One that forgets it must not leave the message without a name, or with another's."""
    async def broken(*args):
        raise RuntimeError(CRISIS_TEXT)
    monkeypatch.setattr(api, "_most_urgent", broken)
    api._trail.set(serving and api._AuditTrail(AuthenticatedUser(user_id=serving, token_type=TokenType.ACCESS), "POST", CHAT))
    task = api._on_message(api._page_refused(None, USER, [("hello", None), ("there", None)], 0.0), USER)
    await asyncio.wait({task})
    assert _is_of(await store.row(), USER, "not_screened_failed", None, action="UNKNOWN __unmatched__")
