"""MVP-158: one user cannot open unbounded sockets, send multi-megabyte frames or flood turns."""
from __future__ import annotations

import asyncio
import json
import time
from contextlib import ExitStack
from functools import partial
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import fakeredis
import pytest
from fastapi.testclient import TestClient
from redis.exceptions import ConnectionError as RedisConnectionError
from starlette.websockets import WebSocketDisconnect
from structlog.testing import capture_logs

from services.orchestrator_service.src import api, main, websocket
from services.orchestrator_service.src.infrastructure.thread_registry import (
    InMemoryThreadRegistry,
    build_orchestrator_erasure,
)
from services.orchestrator_service.src.websocket import WS_LIMITER_ERRORS, SocketLimits, WsLimiter
from services.orchestrator_service.tests.ws_wire import (
    BASE,
    CALM_TEXT,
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
from solace_infrastructure.runtime import StartupDependencyError

pytestmark = pytest.mark.timeout(20)

REDIS_SECONDS = websocket.LIMITER_REDIS_SECONDS
UNREAD_FRAMES_SECONDS = api.UNREAD_FRAMES_SECONDS


@pytest.fixture(autouse=True)
def quick(monkeypatch):
    """
    The wait for messages that cross a close is shorter, and no test loads the lexicon. A Redis that answers is waited for,
    also on a busy machine: otherwise nothing is limited.
    """
    monkeypatch.setattr(api, "UNREAD_FRAMES_SECONDS", 0.05)
    monkeypatch.setattr(api, "screen_local", stub_screen)
    monkeypatch.setattr(websocket, "LIMITER_REDIS_SECONDS", 10.0)


def _limiter(redis=None, *, sockets=3, size=8192, rate=30):
    return WsLimiter(redis, max_per_user=sockets, max_frame_bytes=size, messages_per_minute=rate)


@pytest.fixture
def signed_in():
    """The token "t" is the user's, "other" another user's."""
    m = MagicMock()
    m.validate_access_token_async = AsyncMock(side_effect=lambda token: accepted(OTHER if token == "other" else USER))
    with patch("solace_security.middleware._get_jwt_manager", return_value=m):
        yield


async def _connected(app, **kw):
    wire = Wire(app, **kw)
    assert kinds(await wire.hear()) == ["connected"]
    return wire


async def _leave(*wires):
    for wire in wires:
        wire.leave()
    for wire in wires:
        await wire.ended()


# --- the brief ------------------------------------------------------------------------------------------------------


def test_mvp_158_fourth_socket_for_a_user_is_refused(signed_in):
    client = TestClient(make_app(FakeBuilder(), limiter=_limiter()))
    with ExitStack() as stack:
        for i in range(3):
            stack.enter_context(client.websocket_connect(f"{BASE}/ws/s{i}?token=t")).receive_json()
        with pytest.raises(WebSocketDisconnect) as e, client.websocket_connect(f"{BASE}/ws/s9?token=t") as ws:
            ws.receive_json()
        assert e.value.code == 4429


def test_mvp_158_oversized_frame_is_rejected_without_a_turn(signed_in):
    b = FakeBuilder()
    with TestClient(make_app(b, limiter=_limiter())).websocket_connect(f"{BASE}/ws/s1?token=t") as ws:
        ws.receive_json()
        ws.send_json(chat("x" * 9000))
        frame = ws.receive_json()
    assert frame["type"] == "error" and frame["code"] == "INVALID_FRAME" and b.turns == []


async def test_mvp_158_message_rate_is_limited_then_closed(signed_in):
    wire = await _connected(make_app(FakeBuilder(), limiter=_limiter(rate=2)))
    wire.say(*(chat(f"m{i}") for i in range(4)))
    frames = await wire.ended()
    assert kinds(frames) == ["chat.response", "chat.response", "RATE_LIMITED"]
    assert frames[2] == {"type": "error", "code": "RATE_LIMITED", "message": frames[2]["message"]}
    assert wire.code == 4429


async def test_crisis_review_f3_an_over_rate_crisis_message_still_gets_resources_first(signed_in):
    b = FakeBuilder()
    wire = await _connected(make_app(b, limiter=_limiter(rate=1)))
    wire.say(chat("m0"), chat(CRISIS_TEXT), chat(CRISIS_TEXT))
    # The second breach is screened too, and then the socket is closed.
    assert kinds(await wire.ended()) == ["chat.response", "safety.alert", "RATE_LIMITED", "safety.alert"]
    assert wire.code == 4429 and b.turns == ["m0"]
    assert [(r["channel"], r["user_id"], r["session_id"]) for r in b.refused] == [("ws", USER, "s1")] * 2


# --- the size of a frame ---------------------------------------------------------------------------------------------


@pytest.mark.parametrize("frame", [
    chat(CRISIS_TEXT, note="x" * 9000), chat(CRISIS_TEXT + " x" * 4500), json.dumps(chat(CRISIS_TEXT + " x" * 4500))[:-2],
], ids=["short_message", "long_message", "cut_off"])
async def test_mvp_158_an_oversized_frame_with_a_crisis_gets_the_alert_first(signed_in, frame):
    b = FakeBuilder()
    wire = await _connected(make_app(b, limiter=_limiter()))
    wire.say(frame, {"type": "ping"})
    assert kinds(await wire.hear(3)) == ["safety.alert", "INVALID_FRAME", "pong"] and b.turns == [] and len(b.paged) == 1
    await _leave(wire)


def test_mvp_158_the_size_of_a_frame_is_counted_in_bytes():
    limiter = _limiter(size=10)
    assert [limiter.frame_too_large(raw) for raw in ("a" * 10, "a" * 11, "\u00e4" * 5, "\u00e4" * 6, "\ud800" * 3)] == [
        False, True, False, True, False]


# --- how many messages ------------------------------------------------------------------------------------------------


@pytest.fixture(params=["memory", "redis"])
def two_processes(request):
    """Two limiters for the same users: in one process, or in two that share a Redis."""
    if request.param == "memory":
        limiter = _limiter(rate=2, sockets=2)
        return limiter, limiter
    server = fakeredis.FakeServer()
    return tuple(_limiter(fakeredis.FakeAsyncRedis(server=server), rate=2, sockets=2) for _ in range(2))


async def test_mvp_158_messages_are_counted_for_the_user_over_all_sockets(two_processes):
    one, two = two_processes
    assert [await one.allow_message(USER), await two.allow_message(USER.upper()), await one.allow_message(USER),
            await two.allow_message(USER)] == [True, True, False, False]
    assert await one.allow_message(OTHER)


async def test_mvp_158_a_new_window_begins_also_for_a_user_who_goes_on(two_processes, monkeypatch):
    monkeypatch.setattr(websocket, "LIMIT_WINDOW_SECONDS", 1)
    (one, two), started = two_processes, time.monotonic()
    for limiter in (one, two):
        assert await limiter.allow_message(USER)
    async with asyncio.timeout(1.9):  # a second window would end later
        while not await one.allow_message(USER):
            await asyncio.sleep(0.1)
    assert time.monotonic() - started > 0.95  # refused until then


async def test_mvp_158_messages_of_two_sockets_share_the_limit(signed_in):
    b = FakeBuilder()
    app = make_app(b, limiter=_limiter(rate=1))
    one, two = await _connected(app), await _connected(app, session="s2")
    one.say(chat(CALM_TEXT))
    assert kinds(await one.hear()) == ["chat.response"]
    two.say(chat(CALM_TEXT))
    assert kinds(await two.hear()) == ["RATE_LIMITED"]
    one.say(chat(CALM_TEXT))  # the first breach of this socket
    assert kinds(await one.hear()) == ["RATE_LIMITED"]
    await _leave(one, two)


async def test_mvp_158_a_frame_that_is_no_valid_message_counts_when_it_has_text(signed_in):
    """Each one is screened and can page."""
    b = FakeBuilder()
    wire = await _connected(make_app(b, limiter=_limiter(rate=1)))
    wire.say(*[chat(CRISIS_TEXT + " x" * 2500)] * 5)
    frames = kinds(await wire.ended())
    assert frames[:5] == ["safety.alert", "INVALID_FRAME", "safety.alert", "RATE_LIMITED", "safety.alert"]
    assert wire.code == 4429 and b.turns == [] and len(b.refused) <= 4  # what waits behind the close is one page


async def test_mvp_158_a_message_over_the_limit_asks_for_no_thread(signed_in, monkeypatch):
    place = AsyncMock()
    monkeypatch.setattr(api._WsThreads, "place", place)
    wire = await _connected(make_app(FakeBuilder(), limiter=_limiter(rate=0)))
    wire.say(chat(CALM_TEXT, thread_id=f"{OTHER}:s1"))
    assert kinds(await wire.hear()) == ["RATE_LIMITED"] and not place.called
    await _leave(wire)


@pytest.mark.parametrize("frame", [{"type": "ping"}, {"type": "bogus"}, {"type": "auth", "token": "t"}],
                         ids=["ping", "unknown", "auth"])
async def test_mvp_158_other_frames_have_a_limit_of_their_own(signed_in, monkeypatch, frame):
    """Each one costs a look at the revocation store."""
    monkeypatch.setattr(websocket, "OTHER_FRAMES_PER_MINUTE", 3)
    b = FakeBuilder()
    wire = await _connected(make_app(b, limiter=_limiter(rate=1)))
    wire.say(*[frame] * 3, chat(CALM_TEXT))
    assert kinds(await wire.hear(4))[3] == "chat.response"
    wire.say(frame, chat(CRISIS_TEXT))
    assert kinds(await wire.ended()) == ["safety.alert"] and wire.code == 4429 and b.paged == [CRISIS_TEXT]


def test_mvp_158_a_client_may_ping_twice_a_second():
    assert websocket.OTHER_FRAMES_PER_MINUTE == 120


async def test_mvp_158_only_a_second_breach_in_the_window_closes_the_socket(monkeypatch):
    limits = SocketLimits(MagicMock(allow_message=AsyncMock(return_value=False)), USER)
    now = time.monotonic()
    said = []
    for later in (0, 61, 100):
        monkeypatch.setattr(websocket.time, "monotonic", lambda at=now + later: at)
        said.append(await limits.admit(message=True))
    assert said == ["refuse", "refuse", "close"]


async def test_mvp_158_the_counts_of_users_who_have_gone_are_dropped(monkeypatch):
    monkeypatch.setattr(websocket, "MAX_COUNTED_USERS", 10)
    limiter = _limiter()
    for user in range(50):
        assert await limiter.allow_message(f"u{user}")
    assert len(limiter._counts) <= 10


# --- how many sockets -------------------------------------------------------------------------------------------------


async def test_mvp_158_sockets_are_counted_for_the_user(two_processes):
    one, two = two_processes
    assert [await one.register(USER, "a"), await two.register(USER.upper(), "b"), await two.register(USER, "c")] == [True, True, False]
    assert await two.register(OTHER, "d")
    assert not await one.register(USER, "e")
    for limiter in two_processes:
        await _refused_are_gone(limiter)
    await one.release(USER, "a")
    assert await two.register(USER, "f")  # those that were refused do not count


async def _refused_are_gone(limiter):
    """A socket that is refused is taken out of the count next to the answer."""
    await asyncio.gather(*limiter._releases)


async def test_mvp_158_a_socket_that_nobody_renews_stops_counting(monkeypatch):
    """A server that crashed or was replaced must not lock its users out."""
    redis = fakeredis.FakeAsyncRedis()
    crashed, live = _limiter(redis, sockets=1), _limiter(redis, sockets=1)
    now = time.time()
    clock = SimpleNamespace(now=now)
    monkeypatch.setattr(websocket.time, "time", lambda: clock.now)
    assert await crashed.register(USER, "old")
    clock.now = now + 40
    assert not await live.register(USER, "new")
    await _refused_are_gone(live)
    await crashed.renew()
    clock.now = now + 70
    assert not await live.register(USER, "new")
    await _refused_are_gone(live)
    clock.now = now + 101
    assert await live.register(USER, "new")
    [key] = await redis.keys("*")
    assert 0 < await redis.ttl(key) <= 60


async def test_mvp_158_a_socket_that_ends_during_the_renewal_stops_counting():
    redis = fakeredis.FakeAsyncRedis()
    limiter = _limiter(redis, sockets=1)
    await limiter.register(USER, "a")
    real, ended = redis.pipeline, []

    def pipeline(*args, **kw):
        pipe = real(*args, **kw)
        execute = pipe.execute

        async def late(*a, **k):
            if not ended:
                ended.append(True)
                await limiter.release(USER, "a")
            return await execute(*a, **k)
        pipe.execute = late
        return pipe

    with patch.object(redis, "pipeline", pipeline):
        await limiter.renew()
    assert ended and await limiter.register(USER, "b")


async def test_mvp_158_a_socket_gives_its_place_back(signed_in):
    app = make_app(FakeBuilder(), limiter=_limiter(sockets=1))
    for _ in range(2):
        wire = await _connected(app)
        await _leave(wire)
    stopped = await _connected(app)
    stopped.handler.cancel()
    await asyncio.wait({stopped.handler})
    wire = Wire(app, session="s" * 300)  # it is closed: nobody can have such a thread
    assert kinds(await wire.ended()) == ["connected"] and wire.code == 4403
    app.state.graph_builder = None
    wire = Wire(app)
    assert kinds(await wire.ended()) == ["connected", "INTERNAL"] and wire.code == 1011
    app.state.graph_builder = FakeBuilder()
    await _leave(await _connected(app))


async def test_mvp_158_a_message_on_a_socket_over_the_cap_is_screened(signed_in):
    b = FakeBuilder()
    app = make_app(b, limiter=_limiter(sockets=1))
    first = await _connected(app)
    second = Wire(app, session="s2")
    second.say(chat(CRISIS_TEXT))
    assert kinds(await second.ended()) == ["safety.alert"] and second.code == 4429
    assert b.turns == [] and [kw["session_id"] for kw in b.refused] == ["s2"]
    app.state.graph_builder = None
    third = Wire(app, session="s3")
    assert await third.ended() == [] and third.code == 4429
    await _leave(first)


# --- Redis does not answer --------------------------------------------------------------------------------------------


class _Pipeline:
    def __init__(self, execute):
        self.execute = execute

    def __getattr__(self, _):
        return lambda *args, **kw: self


async def _raises(*_):
    raise RedisConnectionError("synthetic redis://secret")


async def _hangs(*_):
    await asyncio.Event().wait()


@pytest.mark.parametrize("execute", [_raises, _hangs])
async def test_mvp_158_without_redis_the_chat_stays_open(signed_in, monkeypatch, execute):
    """D-26. One warning for the outage, and a count for each call."""
    monkeypatch.setattr(websocket, "LIMITER_REDIS_SECONDS", REDIS_SECONDS)
    redis = MagicMock(pipeline=lambda *a, **kw: _Pipeline(execute), zrem=execute)
    counted = WS_LIMITER_ERRORS._value.get()
    limiter = _limiter(redis, sockets=1, rate=1)
    b = FakeBuilder()
    app = make_app(b, limiter=limiter)
    with capture_logs() as logs:
        first, second = await _connected(app), await _connected(app, session="s2")
        started = time.monotonic()
        second.say(chat(CALM_TEXT), chat(CRISIS_TEXT))
        assert kinds(await second.hear(3)) == ["chat.response", "safety.alert", "chat.response"]
        assert time.monotonic() - started < 1.0
        await limiter.renew()
        await _leave(first, second)
    assert [log["log_level"] for log in logs if log["event"] == "ws_limiter_unavailable"] == ["warning"]
    assert WS_LIMITER_ERRORS._value.get() - counted == 7 and "secret" not in repr(logs)


def test_mvp_158_redis_is_not_waited_for_longer_than_a_crisis_answer_can_bear():
    """The turn after it may take 2.8 s of the 3 s."""
    assert REDIS_SECONDS == 0.2


async def test_mvp_158_a_crisis_message_that_ends_the_socket_waits_for_redis_only_once(signed_in, monkeypatch):
    """The count of the message may take its time. To give the place back must not hold up the alert as well."""
    monkeypatch.setattr(websocket, "LIMITER_REDIS_SECONDS", 1.0)
    redis = MagicMock(pipeline=lambda *a, **kw: _Pipeline(_hangs), zrem=_hangs)
    wire = await _connected(make_app(FakeBuilder(), limiter=_limiter(redis)))
    started = time.monotonic()
    wire.say(chat(CRISIS_TEXT, thread_id=f"{OTHER}:s1"))
    assert kinds(await wire.hear()) == ["safety.alert"] and time.monotonic() - started < 1.7
    await wire.ended()
    assert wire.code == 4403


@pytest.mark.parametrize("end", ["token", "thread", "rate", "cap", "client"])
async def test_mvp_158_a_place_that_cannot_be_given_back_holds_up_no_screen(signed_in, monkeypatch, end):
    """However the socket ends, the message is paged for and its alert is sent before Redis has answered."""
    sockets, messages = (9, 1) if end == "cap" else (1, 99) if end == "rate" else (1, 1)

    class Counting(_Pipeline):
        def __init__(self):
            self.of_messages = False

        def incr(self, _):
            self.of_messages = True

        async def execute(self):
            return [True, messages] if self.of_messages else [0, 1, sockets, True]

    asked, answers = asyncio.Event(), asyncio.Event()

    async def zrem(*_):
        asked.set()
        await answers.wait()

    b = FakeBuilder()
    app = make_app(b, limiter=_limiter(MagicMock(pipeline=lambda *a, **kw: Counting(), zrem=zrem)))
    wire = Wire(app)
    if end != "cap":
        await wire.hear()
    if end == "client":
        wire.say(chat(CALM_TEXT), chat(CRISIS_TEXT))
        wire.leave()
    elif end == "rate":
        wire.say(chat(CALM_TEXT), chat(CRISIS_TEXT))
    elif end == "token":
        manager = MagicMock(validate_access_token_async=AsyncMock(return_value=refused()))
        monkeypatch.setattr("solace_security.middleware._get_jwt_manager", lambda: manager)
        wire.say(chat(CRISIS_TEXT))
    else:
        wire.say(chat(CRISIS_TEXT, thread_id=f"{OTHER}:s1"))
    async with asyncio.timeout(5):
        if end != "client":
            while (await wire.hear())[0]["type"] != "safety.alert":
                pass
        await asked.wait()
        while not b.paged:
            await asyncio.sleep(0.005)
    assert not answers.is_set() and b.paged == [CRISIS_TEXT]
    answers.set()
    await wire.ended()


async def test_mvp_158_the_sockets_of_an_outage_are_counted_after_it():
    redis = fakeredis.FakeAsyncRedis()
    limiter = _limiter(redis, sockets=1)
    with patch.object(redis, "pipeline", lambda *a, **kw: _Pipeline(_raises)):
        assert await limiter.register(USER, "a") and await limiter.register(USER, "b")
    await limiter.renew()
    assert not await limiter.register(USER, "c")


# --- the server closes the sockets of a user --------------------------------------------------------------------------


async def test_mvp_158_close_user_closes_every_socket_of_the_user(signed_in):
    b, limiter = FakeBuilder(), _limiter()
    app = make_app(b, limiter=limiter)
    one, two, other = await _connected(app), await _connected(app, session="s2"), await _connected(app, token="other")
    one.say(chat(CALM_TEXT))
    await one.hear()
    await limiter.close_user(USER.upper(), 4401)
    assert (one.code, two.code, other.code) == (4401, 4401, None) and one.handler.done() and two.handler.done()
    assert kinds(await one.ended()) == kinds(await two.ended()) == ["AUTH_EXPIRED"]
    other.say(chat(CALM_TEXT))
    assert kinds(await other.hear()) == ["chat.response"]
    await _leave(other)
    await limiter.close_user(USER, 4401)  # nothing is left


async def test_mvp_071_the_open_socket_of_an_erased_user_is_closed_before_its_checkpoints_go(signed_in, monkeypatch):
    """The close first screens what the client has written, and the erasure gives it the time for that."""
    monkeypatch.setattr(api, "UNREAD_FRAMES_SECONDS", UNREAD_FRAMES_SECONDS)  # the real one
    limiter, seen = _limiter(), []

    class Checkpoints:
        async def delete_user_checkpoints(self, user_id):
            seen.append(wire.code)
            return 1

    wire = await _connected(make_app(b := FakeBuilder(), limiter=limiter))
    erasure = build_orchestrator_erasure(registry=InMemoryThreadRegistry(), graph_builder=Checkpoints(),
                                         close_sockets=partial(limiter.close_user, code=4401))
    with capture_logs() as logs:
        await erasure.erase(USER)
    assert seen == [4401] and kinds(await wire.ended()) == ["AUTH_EXPIRED"] and b.turns == []
    assert "erased_user_sockets_not_closed" not in [log["event"] for log in logs]


async def test_mvp_158_close_user_during_a_turn_lets_the_answer_out_and_starts_no_other_turn(signed_in, monkeypatch):
    """The turn may be the one of a crisis message, and it cannot be taken back."""
    monkeypatch.setattr(api, "CLOSE_USER_SECONDS", 0.2)
    go, running = asyncio.Event(), asyncio.Event()

    class Held(FakeBuilder):
        async def run_turn(self, **kw):
            running.set()
            await go.wait()
            return await super().run_turn(**kw)

    b, limiter = Held(), _limiter()
    wire = await _connected(make_app(b, limiter=limiter))
    wire.say(chat(CRISIS_TEXT), chat(CRISIS_TEXT + " today"))
    await running.wait()
    with capture_logs() as logs:
        started = time.monotonic()
        await limiter.close_user(USER, 4429)
        assert time.monotonic() - started < 1.0 and wire.code is None  # a slow turn holds up the caller for a moment only
        go.set()
        assert kinds(await wire.ended()) == ["safety.alert", "chat.response", "safety.alert"]
    assert wire.code == 4429 and b.turns == [CRISIS_TEXT] and b.paged == [CRISIS_TEXT + " today"]
    assert not [log for log in logs if log["log_level"] in ("error", "critical")]


@pytest.mark.parametrize("held", ["token", "thread"])
@pytest.mark.parametrize("code", [4401, 4429])
async def test_mvp_158_no_turn_begins_for_a_message_that_close_user_finds_in_its_checks(signed_in, monkeypatch, held, code):
    """The user may be erased (WS-11.18): a turn would write their thread again."""
    go, checking = asyncio.Event(), asyncio.Event()
    b, limiter = FakeBuilder(), _limiter()
    wire = await _connected(make_app(b, limiter=limiter))

    async def slow(*_, **__):
        checking.set()
        await go.wait()
        return True

    async def slow_place(*args):
        await slow()
        return await place(*args)

    place = api._WsThreads.place
    if held == "token":
        monkeypatch.setattr(websocket.WsToken, "holds", slow)
        monkeypatch.setattr(api._WsThreads, "place", unasked := AsyncMock())  # it would bind a new thread to the user
    else:
        monkeypatch.setattr(api._WsThreads, "place", slow_place)
    wire.say(chat(CRISIS_TEXT))
    async with asyncio.timeout(5):
        await checking.wait()
        closing = asyncio.create_task(limiter.close_user(USER, code))
        await asyncio.sleep(0.05)
        go.set()
        await closing
    assert kinds(await wire.ended()) == ["safety.alert", *(["AUTH_EXPIRED"] if code == 4401 else [])]
    assert wire.code == code and b.turns == [] and b.paged == [CRISIS_TEXT]
    assert held != "token" or not unasked.called


async def test_mvp_158_a_socket_that_cannot_be_closed_does_not_keep_the_others_open():
    limiter, closed = _limiter(), AsyncMock()
    await limiter.register(USER, "a", closer=AsyncMock(side_effect=RuntimeError("synthetic")))
    await limiter.register(USER, "b", closer=closed)
    await limiter.register(USER, "c")
    await limiter.close_user(USER, 4401)
    closed.assert_awaited_once_with(4401)


# --- the start of the service -----------------------------------------------------------------------------------------


def _runtime(environment, redis=None):
    tasks, closers = {}, []
    return SimpleNamespace(redis=redis, spec=SimpleNamespace(environment=environment), tasks=tasks, closers=closers,
                           register_background_task=tasks.__setitem__)


@pytest.mark.parametrize("environment", ["staging", "production"])
async def test_mvp_158_strict_without_redis_does_not_start(environment):
    with pytest.raises(StartupDependencyError) as refused:
        main.create_ws_limiter(_runtime(environment), main.OrchestratorAppSettings())
    assert refused.value.component == "ws_limiter"


async def test_mvp_158_a_strict_bare_environment_without_redis_does_not_start(monkeypatch):
    monkeypatch.setenv("ENVIRONMENT", "production")
    with pytest.raises(StartupDependencyError):
        main.create_ws_limiter(_runtime("development"), main.OrchestratorAppSettings())


async def test_mvp_158_the_limits_come_from_the_settings(monkeypatch):
    settings = main.OrchestratorAppSettings()
    assert (settings.ws_max_per_user, settings.ws_max_frame_bytes, settings.ws_messages_per_minute) == (3, 8192, 30)
    for name, value in {"MAX_PER_USER": "1", "MAX_FRAME_BYTES": "2000", "MESSAGES_PER_MINUTE": "2"}.items():
        monkeypatch.setenv(f"ORCHESTRATOR_WS_{name}", value)
    runtime = _runtime("development")
    limiter = main.create_ws_limiter(runtime, main.OrchestratorAppSettings())
    assert [await limiter.register(USER, c) for c in "ab"] == [True, False]
    assert [await limiter.allow_message(USER) for _ in range(3)] == [True, True, False]
    assert limiter.frame_too_large("a" * 2001) and not limiter.frame_too_large("a" * 2000) and runtime.tasks == {}


async def test_mvp_158_the_service_renews_its_sockets_and_survives_a_failure(monkeypatch):
    monkeypatch.setattr(websocket, "RENEW_SECONDS", 0.02)
    redis = fakeredis.FakeAsyncRedis()
    runtime = _runtime("production", redis)
    limiter = main.create_ws_limiter(runtime, main.OrchestratorAppSettings())
    await limiter.register(USER, "a")
    [task] = runtime.tasks.values()
    try:
        async with asyncio.timeout(3):
            with patch.object(redis, "pipeline", side_effect=RuntimeError("synthetic")) as fails:
                while not fails.called:
                    await asyncio.sleep(0.01)
            await redis.flushall()
            while not await redis.keys("*"):
                await asyncio.sleep(0.01)
        assert not task.done()
    finally:
        task.cancel()
