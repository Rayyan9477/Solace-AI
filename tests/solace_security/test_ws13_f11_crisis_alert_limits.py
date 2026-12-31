"""WS-13.F11: the shared limiter on the crisis-alert routes, which the edge publishes for clinicians."""
from __future__ import annotations

import asyncio
import time
from collections import Counter
from types import SimpleNamespace

import httpx
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from structlog.testing import capture_logs

from solace_infrastructure.runtime.http import RequestContextMiddleware, install_cors
from solace_security import rate_limit
from solace_security.rate_limit import build_rate_limiter, classify_route, install_rate_limiting

ALERTS = "/api/v1/notifications/crisis-alerts"
LINK = f"{ALERTS}/ack/synthetic-token"
EMAIL = "/api/v1/notifications/email"
ADDRESS = {"x-forwarded-for": "198.51.100.7"}


class _DownRedis:
    async def eval(self, *_args):
        raise ConnectionError("redis down")

    ttl = eval


class _CountingRedis:
    """A Redis that works. ``asked`` is how many requests came to it, ``counted`` how many it had from other processes."""

    def __init__(self, counted: int = 0) -> None:
        self.asked, self._counts, self._counted = 0, Counter(), counted

    async def eval(self, _script, _keys, key, _window):
        self.asked += 1
        self._counts[key] += 1
        return self._counts[key] + self._counted

    async def ttl(self, _key):
        return 42


class _MendedRedis(_CountingRedis):
    """Down until ``down`` is set to False."""

    down = True

    async def eval(self, *args):
        if self.down:
            raise ConnectionError("redis down")
        return await super().eval(*args)


class _Clock:
    def __init__(self) -> None:
        self.now = time.monotonic()

    def monotonic(self) -> float:
        return self.now


class _MinuteRedis:
    """A Redis whose keys end: a minute after the first count, on ``clock``, and TTL in whole seconds as the real one."""

    def __init__(self, clock: _Clock) -> None:
        self._clock, self._keys = clock, {}

    async def eval(self, _script, _keys, key, window):
        ends, count = self._keys.get(key, (0.0, 0))
        if ends <= self._clock.now:
            ends, count = self._clock.now + window, 0
        self._keys[key] = ends, count + 1
        return count + 1

    async def ttl(self, key):
        return int(self._keys[key][0] - self._clock.now + 0.5)


@pytest.fixture
def clock(monkeypatch) -> _Clock:
    """The clock of the limiter: it stands still until a test moves it."""
    clock = _Clock()
    monkeypatch.setattr(rate_limit, "time", clock)
    return clock


class _Jwt:
    def read_access_token_claims(self, token):
        ok = token.startswith("good-")
        return SimpleNamespace(success=ok, user_id=token.removeprefix("good-") if ok else None)


@pytest.fixture(autouse=True)
def _env(monkeypatch):
    monkeypatch.delenv("REDIS_URL", raising=False)
    monkeypatch.delenv("RATE_LIMIT_OVERRIDES_JSON", raising=False)
    monkeypatch.setenv("TRUSTED_PROXY_HOPS", "1")
    monkeypatch.setattr("solace_security.middleware._get_jwt_manager", lambda: _Jwt())
    monkeypatch.setattr(rate_limit, "CRISIS_ALERT_REFUSAL_SECONDS", 0.0)


def _client(public_paths: tuple[str, ...] = (ALERTS,), **kwargs) -> TestClient:
    app = FastAPI()

    @app.api_route("/{path:path}", methods=["GET", "POST", "OPTIONS"])
    async def anything(path: str) -> dict[str, str]:
        return {"path": path}

    spec = SimpleNamespace(service_name="notification-service", environment="development", rate_limited=True, edge=False,
                           public_paths=public_paths)
    install_rate_limiting(app, spec, force=True, **kwargs)
    return TestClient(app)


def _codes(client: TestClient, path: str, count: int, method: str = "GET", **headers: str) -> list[int]:
    return [client.request(method, path, headers={**ADDRESS, **headers}).status_code for _ in range(count)]


@pytest.mark.parametrize("path,route", [
    (LINK, "crisis-alert-link"), (f"{ALERTS}/ack/", "crisis-alert"), (ALERTS, "crisis-alert"), (f"{ALERTS}/", "crisis-alert"),
    (f"{ALERTS}/7/acknowledge", "crisis-alert"), (f"{ALERTS}/7/resolve", "crisis-alert"), (f"{ALERTS}-x/7", None), (EMAIL, None)])
def test_the_crisis_alert_routes_are_named_and_are_no_auth_routes(path, route):
    """No auth route: with the counter store down they stay open, so that no clinician is locked out."""
    assert classify_route(path) == (route, False)


def test_a_flood_of_links_from_one_address_ends_after_60_a_minute():
    client = _client()
    assert _codes(client, LINK, 61) == [200] * 60 + [429]
    assert _codes(client, f"{ALERTS}/ack/another", 1, "POST") == [429]  # one budget for every token
    assert client.get(LINK, headers={"x-forwarded-for": "203.0.113.9"}).status_code == 200


def test_a_login_buys_no_more_links():
    client = _client()
    _codes(client, LINK, 60)
    assert _codes(client, LINK, 1, authorization="Bearer good-patient") == [429]


def test_a_flood_does_not_lock_out_the_clinician_who_signed_in_at_the_same_address():
    client = _client()
    _codes(client, LINK, 61)
    by_id = f"{ALERTS}/7/acknowledge"
    assert _codes(client, by_id, 61, "POST") == [200] * 60 + [429]  # without a login: by address, apart from the links
    assert _codes(client, by_id, 1, "POST", authorization="Bearer forged") == [429]
    assert _codes(client, by_id, 60, "POST", authorization="Bearer good-clinician") == [200] * 60


def test_the_routes_stay_open_when_redis_fails_and_keep_their_limit(clock):
    """The outage locks nobody out, and a flood cannot make one to get rid of the limit: Redis can seem down for a moment."""
    client = _client(redis_client=_DownRedis())
    assert _codes(client, LINK, 65) == [200] * 60 + [429] * 5
    clock.now += 4
    assert _codes(client, LINK, 1) == [429]
    assert _codes(client, f"{ALERTS}/7/resolve", 65, "POST") == [200] * 60 + [429] * 5
    assert _codes(client, f"{ALERTS}/7/resolve", 60, "POST", authorization="Bearer good-clinician") == [200] * 60
    assert client.get(LINK, headers={"x-forwarded-for": "203.0.113.9"}).status_code == 200


def test_while_redis_stays_down_a_clinic_has_more_links(clock):
    """Nobody can sign in then (503), so the links are all that the clinicians behind one address have."""
    client = _client(redis_client=_DownRedis())
    _codes(client, LINK, 61)
    clock.now += 5
    assert _codes(client, LINK, 241) == [200] * 240 + [429]  # 300 in the minute
    assert _codes(client, f"{ALERTS}/7/resolve", 301, "POST") == [200] * 300 + [429]
    clock.now += 60
    assert _codes(client, LINK, 301) == [200] * 300 + [429]


def test_the_first_answer_of_redis_ends_the_higher_limit(clock):
    redis = _MendedRedis()
    client = _client(redis_client=redis)
    _codes(client, LINK, 1)
    clock.now += 61
    assert _codes(client, LINK, 100) == [200] * 100
    redis.down = False
    assert _codes(client, LINK, 2) == [200, 429]  # Redis allows the first, and that answer ends the outage
    assert _codes(client, LINK, 61, **{"x-forwarded-for": "203.0.113.9"}) == [200] * 60 + [429]


@pytest.mark.parametrize("path,limit", [(LINK, 60), (f"{ALERTS}/7/resolve", 60), ("/api/v1/auth/login", 20),
                                        ("/api/v1/auth/password/forgot", 5)])
def test_a_caller_over_the_limit_costs_no_more_calls_of_redis(path, limit):
    """Thousands of them at once made Redis seem down: the crisis alerts were then open to the flood, and nobody could sign in."""
    redis = _CountingRedis()
    client = _client(redis_client=redis, public_paths=())
    refused = [client.post(path, headers=ADDRESS) for _ in range(limit + 40)][limit:]
    assert {r.status_code for r in refused} == {429} and 0 < int(refused[0].headers["retry-after"]) <= 42
    assert refused[0].headers["x-ratelimit-limit"] == str(limit)
    assert redis.asked == 2 * limit  # the limit of the route and the general one


def test_a_refusal_of_redis_holds_until_its_minute_ends_without_another_call(monkeypatch):
    """The other processes have used up the limit."""
    redis, now = _CountingRedis(counted=60), time.monotonic()
    client = _client(redis_client=redis)
    assert _codes(client, LINK, 5) == [429] * 5 and redis.asked == 2
    monkeypatch.setattr(rate_limit, "time", SimpleNamespace(monotonic=lambda: now + 50))  # its minute had 42 s left
    assert _codes(client, LINK, 5) == [429] * 5 and redis.asked == 4


@pytest.mark.parametrize("path,limit", [(LINK, 60), (f"{ALERTS}/7/resolve", 60), ("/api/v1/auth/login", 20)])
def test_steady_callers_under_the_limit_are_never_refused(clock, path, limit):
    """The count ran on from minute to minute when requests came at the turn of one: a clinic whose sign-ins stayed under the
    limit was refused after some minutes (seen in the live phrase recall: 500 sign-ins in three minutes, 500 a minute allowed)."""
    client = _client(redis_client=_MinuteRedis(clock), public_paths=())
    codes, pause = [], 2 * 60 / (limit * 0.9)
    for _ in range(10 * limit):  # two at a time, as a page asks
        codes += _codes(client, path, 1, "POST")
        clock.now += 0.7
        codes += _codes(client, path, 1, "POST")
        clock.now += pause - 0.7
    assert codes.count(200) == len(codes), f"the first refusal came after {codes.index(429)} requests"


def test_a_new_minute_of_redis_has_the_full_limit_and_no_more(clock):
    client = _client(redis_client=_MinuteRedis(clock))
    assert _codes(client, LINK, 50) == [200] * 50
    clock.now += 59.8
    assert _codes(client, LINK, 5) == [200] * 5
    clock.now += 0.4
    assert _codes(client, LINK, 61) == [200] * 60 + [429]


def test_the_minute_of_the_general_limit_is_not_that_of_the_route(clock):
    """The answer of the limiter is that of the limit with the least left, and the general one has a minute of its own."""
    client = _client(redis_client=_MinuteRedis(clock), public_paths=())
    _codes(client, EMAIL, 1)
    clock.now += 50
    assert _codes(client, LINK, 1) == [200]
    clock.now += 11
    _codes(client, EMAIL, 990)
    assert _codes(client, LINK, 11) == [200] * 10 + [429]  # 1000 in all


def test_an_outage_closes_the_sign_in_and_uses_up_nobody_s_limit():
    """D-26: 503 and not 429, so that the app tries again when Redis is back."""
    client = _client(redis_client=_DownRedis(), public_paths=())
    assert _codes(client, "/api/v1/auth/login", 45, "POST") == [503] * 45


@pytest.mark.parametrize("overrides", ["", '{"chat-message": 2}'])
def test_a_chat_message_is_served_in_an_outage_however_many_there_are(monkeypatch, overrides):
    """Also when the operator has set a limit for them: one can be a crisis message."""
    monkeypatch.setenv("RATE_LIMIT_OVERRIDES_JSON", overrides)
    client = _client(redis_client=_DownRedis(), public_paths=())
    assert _codes(client, "/api/v1/orchestrator/chat", 70, "POST") == [200] * 70


@pytest.mark.parametrize("asked", [{}, {"origin": "https://app.example.test"}, {"access-control-request-method": "POST"}])
def test_an_options_request_that_is_no_preflight_counts(asked):
    client = _client()
    assert _codes(client, LINK, 61, "OPTIONS", **asked) == [200] * 60 + [429]


def test_a_preflight_counts_nothing():
    client = _client()
    asked = {"origin": "https://app.example.test", "access-control-request-method": "POST"}
    assert _codes(client, LINK, 61, "OPTIONS", **asked) == [200] * 61


def test_the_internal_routes_are_not_limited():
    client = _client()
    assert _codes(client, EMAIL, 1100, "POST") == [200] * 1100


def test_an_operator_can_change_the_limits(monkeypatch):
    monkeypatch.setenv("RATE_LIMIT_OVERRIDES_JSON", '{"crisis-alert-link": 2, "crisis-alert": 3}')
    limiter = build_rate_limiter("notification-service", redis_client=None)
    assert [limiter.get_policy(limiter._route_policies[route][0]).limit for route in ("crisis-alert-link", "crisis-alert")] == [2, 3]
    assert _codes(_client(), LINK, 3) == [200, 200, 429]


def test_a_refusal_comes_late_so_that_a_flood_leaves_the_pager_its_time(monkeypatch):
    """The pager runs on the same event loop. A flood that gets its 429 at once sends the next request at once: 1000 open
    connections then held a detection up for 5 s, which is more than without the limiter."""
    monkeypatch.setattr(rate_limit, "CRISIS_ALERT_REFUSAL_SECONDS", 0.4)
    monkeypatch.setenv("RATE_LIMIT_OVERRIDES_JSON", '{"crisis-alert-link": 1, "auth-login": 1}')
    client = _client()

    def seconds(path: str) -> tuple[int, bool]:
        began = time.monotonic()
        return client.get(path, headers=ADDRESS).status_code, time.monotonic() - began >= 0.4

    assert [seconds(LINK), seconds(LINK), seconds(EMAIL)] == [(200, False), (429, True), (200, False)]


async def _at_once(app: FastAPI, count: int, **request) -> list[tuple[float, int, str | None]]:
    """``count`` requests at the same time: the seconds, the status and the Connection header of each."""
    async def one(client: httpx.AsyncClient) -> tuple[float, int, str | None]:
        began = time.monotonic()
        content = request.get("content")
        answer = await client.request(request.get("method", "POST"), LINK, headers={**ADDRESS, **request.get("headers", {})},
                                      content=content() if content else None)
        return time.monotonic() - began, answer.status_code, answer.headers.get("connection")

    async with httpx.AsyncClient(transport=httpx.ASGITransport(app), base_url="http://probe") as client:
        return await asyncio.gather(*(one(client) for _ in range(count)))


@pytest.fixture
def used_up(monkeypatch) -> FastAPI:
    """The one request for a link that the address had is used up."""
    monkeypatch.setenv("RATE_LIMIT_OVERRIDES_JSON", '{"crisis-alert-link": 1}')
    client = _client()
    assert _codes(client, LINK, 2) == [200, 429]
    monkeypatch.setattr(rate_limit, "CRISIS_ALERT_REFUSAL_SECONDS", 1.0)
    return client.app


async def _bytes(size: int):
    for _ in range(size // 1000):
        yield b"x" * 1000


@pytest.mark.parametrize("request_,kilobytes", [
    ({}, 36), ({"content": lambda: _bytes(1000)}, 36), ({"content": lambda: _bytes(100_000)}, 36), ({"headers": {"content-length": "8192"}}, 36),
    ({"headers": {"x-long": "y" * 20_000}}, 76), ({"headers": {f"h{n}": "" for n in range(100)}}, 58)],
    ids=["nothing", "a small body of unknown length", "a large one", "a small body", "long headers", "many headers"])
async def test_only_so_many_refusals_are_held_and_the_others_go_out_at_once(used_up, monkeypatch, request_, kilobytes):
    """Each one takes memory while it waits, with its headers: without a limit a flood of them got the process killed. The
    body takes none, however its length is stated, because it is read and dropped."""
    monkeypatch.setattr(rate_limit, "MAX_HELD_REFUSAL_BYTES", 3 * kilobytes * 1024)
    for _ in range(2):  # the places are free again after the first round
        answers = await _at_once(used_up, 12, **request_)
        assert {status for _, status, _ in answers} == {429}
        assert [close for spent, _, close in answers if spent >= 1.0] == [None] * 3, answers
        assert {close for spent, _, close in answers if spent < 1.0} == {"close"}


@pytest.mark.parametrize("request_", [{"headers": {"content-length": "990000"}}, {"content": lambda: _bytes(200_000)}])
async def test_a_refusal_with_a_very_large_body_is_not_held(used_up, request_):
    """The answer ends the connection, so nothing more of the body is read."""
    for spent, status, close in await _at_once(used_up, 3, **request_):
        assert (spent < 1.0, status, close) == (True, 429, "close")


async def test_a_body_that_does_not_end_is_held_no_longer_than_any_other(used_up):
    async def never_ends():
        yield b"x"
        await asyncio.sleep(30)

    [(spent, status, close)] = await _at_once(used_up, 1, content=never_ends)
    assert (1.0 <= spent < 10.0, status, close) == (True, 429, "close")


async def test_the_more_are_held_the_longer_so_that_they_do_not_go_out_together(used_up, monkeypatch):
    monkeypatch.setattr(rate_limit, "MAX_HELD_ANSWERS", 10)
    spent = sorted(seconds for seconds, *_ in await _at_once(used_up, 10))
    assert spent[0] < 2.0 and spent[-1] >= 5.0 and spent[5] >= 3.0  # from 1 s, in this test, to 6 s


async def test_no_refusal_is_held_longer_than_a_few_seconds(used_up):
    """The edge keeps every held request open, also when its client has left. The wait used to grow with their number, up to
    22 s, so that some hundred requests a second piled up until the kernel killed the edge."""
    spent = [seconds for seconds, *_ in await _at_once(used_up, 1500)]
    assert max(spent) < 6.5


async def test_a_flood_writes_one_log_line_a_second(used_up, monkeypatch, clock):
    """The two lines of a refusal took nine tenths of its time, and that is the time of the pager."""
    monkeypatch.setattr(rate_limit, "CRISIS_ALERT_REFUSAL_SECONDS", 0.0)
    monkeypatch.setattr(rate_limit, "MAX_HELD_ANSWERS", 0)
    app = RequestContextMiddleware(used_up, service_name="notification-service")
    clock.now += 1.1  # after the line of the fixture
    with capture_logs() as lines:
        first = await _at_once(app, 40)
        clock.now += 1.1
        second = await _at_once(app, 5)
    assert {status for _, status, _ in first + second} == {429}
    refused = [line for line in lines if line["event"] == "rate_limit_exceeded"]
    assert [line["refusals"] for line in refused] == [1, 40]  # nobody is lost: the second line stands for those since the first
    assert [line["log_level"] for line in lines if line["event"] == "http_request"].count("info") == 2


async def test_only_the_preflights_over_60_a_minute_come_late(monkeypatch):
    """A refused preflight would keep a clinician at the same address out. A flood of them took the pager its time."""
    client = _client()
    install_cors(client.app, ["https://app.example.test"], paths=(ALERTS,))
    asked = {"origin": "https://app.example.test", "access-control-request-method": "POST"}
    assert _codes(client, LINK, 60, "OPTIONS", **asked) == [200] * 60
    monkeypatch.setattr(rate_limit, "CRISIS_ALERT_REFUSAL_SECONDS", 0.5)

    def seconds(path: str = LINK, **headers: str) -> tuple[int, bool]:
        began = time.monotonic()
        return client.options(path, headers={**ADDRESS, **asked, **headers}).status_code, time.monotonic() - began >= 0.5

    assert [seconds(), seconds(**{"x-forwarded-for": "203.0.113.9"}), seconds(EMAIL)] == [(200, True), (200, False), (200, False)]
    assert _codes(client, LINK, 1) == [200]  # they use up nobody's requests


def test_the_refusal_of_any_other_route_comes_at_once(monkeypatch):
    """Above all that of a chat message: it holds the crisis resources."""
    monkeypatch.setattr(rate_limit, "CRISIS_ALERT_REFUSAL_SECONDS", 30.0)
    monkeypatch.setenv("RATE_LIMIT_OVERRIDES_JSON", '{"chat-message": 1}')
    app = FastAPI()
    install_rate_limiting(app, SimpleNamespace(service_name="orchestrator-service", environment="development"), force=True)
    began = time.monotonic()
    answers = [TestClient(app).post("/api/v1/orchestrator/chat", headers=ADDRESS) for _ in range(2)]
    assert answers[-1].status_code == 429 and "crisis_resources" in answers[-1].json()
    assert time.monotonic() - began < 10
