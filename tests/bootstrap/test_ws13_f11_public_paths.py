"""WS-13.F11: a service that is not an edge service, but of which the edge publishes some paths.

``ServiceRuntimeSpec.public_paths`` names them. They get the CORS of an edge service, the rate limiter and a small body
limit; every other path of the service stays as closed as before. The second half is for every public service: how many
bodies without a valid bearer may be unread at once.
"""
from __future__ import annotations

import asyncio
import json
from contextlib import asynccontextmanager
from types import SimpleNamespace

import pytest
from fastapi import APIRouter, FastAPI, Request
from fastapi.testclient import TestClient
from pydantic import BaseModel

from solace_infrastructure.runtime import ServiceRuntimeSpec, StartupDependencyError, create_service_app
from solace_infrastructure.runtime import http as runtime_http
from solace_security.rate_limit import install_rate_limiting

APP_ORIGIN = "https://app.example.test"
PREFLIGHT = {"Origin": APP_ORIGIN, "Access-Control-Request-Method": "POST",
             "Access-Control-Request-Headers": "authorization,content-type"}
OPEN, CLOSED = "/api/v1/things/open", "/api/v1/things/closed"
CHAT = "/api/v1/orchestrator/chat"

router = APIRouter()


class Note(BaseModel):
    text: str


@router.get(OPEN)
@router.get(OPEN + "/{item}")
@router.get(OPEN + "-not")
@router.get(CLOSED)
async def read(item: str = "") -> dict[str, str]:
    return {"item": item}


@router.post(OPEN)
@router.post(CLOSED)
@router.post(CHAT)
@router.post("/api/v1/auth/login")
async def write(note: Note, request: Request) -> dict[str, int]:
    request.app.state.served = getattr(request.app.state, "served", 0) + 1
    return {"length": len(note.text)}


@pytest.fixture(autouse=True)
def _env(monkeypatch):
    for name in ("REDIS_URL", "RATE_LIMIT_OVERRIDES_JSON"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("CORS_ALLOWED_ORIGINS", APP_ORIGIN)
    monkeypatch.setenv("TRUSTED_PROXY_HOPS", "1")


def _spec(**overrides) -> ServiceRuntimeSpec:
    return ServiceRuntimeSpec(**{"service_name": "notification-service", "environment": "development",
                                 "public_paths": (OPEN,), **overrides})


def _app(spec: ServiceRuntimeSpec) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app):
        yield

    return create_service_app(spec, lifespan=lifespan, routers=[(router, "")], title="public paths")


# --- CORS ------------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("path", [OPEN, OPEN + "/7"])
def test_a_browser_may_call_a_published_path(path):
    with TestClient(_app(_spec())) as client:
        preflight = client.options(path, headers=PREFLIGHT)
        answer = client.get(path, headers={"Origin": APP_ORIGIN})
    assert (preflight.status_code, preflight.headers["access-control-allow-origin"]) == (200, APP_ORIGIN)
    assert (answer.status_code, answer.headers["access-control-allow-origin"]) == (200, APP_ORIGIN)


@pytest.mark.parametrize("path", [CLOSED, OPEN + "-not", "/live"])
def test_every_other_path_stays_closed_to_browsers(path):
    with TestClient(_app(_spec())) as client:
        preflight = client.options(path, headers=PREFLIGHT)
        answer = client.get(path, headers={"Origin": APP_ORIGIN})
    assert preflight.status_code == 405 and answer.status_code == 200
    assert not [name for r in (preflight, answer) for name in r.headers if name.startswith("access-control")]


def test_a_foreign_origin_is_not_allowed_on_a_published_path():
    with TestClient(_app(_spec())) as client:
        refused = client.options(OPEN, headers={**PREFLIGHT, "Origin": "https://evil.example.test"})
    assert refused.status_code == 400 and "access-control-allow-origin" not in refused.headers


def test_the_app_may_read_the_advice_header():
    with TestClient(_app(_spec())) as client:
        exposed = client.get(OPEN, headers={"Origin": APP_ORIGIN}).headers["access-control-expose-headers"]
    assert "X-Advice" in {name.strip() for name in exposed.split(",")}


@pytest.mark.parametrize("origins", ["", "*", "http://app.example.test"])
def test_strict_refuses_to_start_without_usable_origins_for_the_published_paths(monkeypatch, origins):
    monkeypatch.setenv("CORS_ALLOWED_ORIGINS", origins)
    with pytest.raises(StartupDependencyError, match="cors"):
        _app(_spec(environment="production"))


def test_a_service_without_published_paths_needs_no_origins(monkeypatch):
    monkeypatch.delenv("CORS_ALLOWED_ORIGINS")
    _app(_spec(environment="production", public_paths=()))


@pytest.mark.parametrize("overrides", [{"public_paths": ("api",)}, {"public_paths": ("/api/",)}, {"public_paths": "/api"},
                                       {"public_paths": ("/api",), "edge": True}, {"max_public_body_bytes": 0}])
def test_the_spec_refuses_paths_that_would_not_match_what_the_edge_publishes(overrides):
    with pytest.raises(ValueError):
        _spec(**overrides)


# --- the rate limiter ------------------------------------------------------------------------------------------------


def test_the_limiter_counts_the_published_paths_only(monkeypatch):
    app = _app(_spec())
    install_rate_limiting(app, _spec(rate_limited=True), force=True)
    with TestClient(app) as client:
        limited = [client.get(OPEN, headers={"x-forwarded-for": "198.51.100.7"}) for _ in range(3)]
        internal = [client.get(CLOSED, headers={"x-forwarded-for": "198.51.100.7"}) for _ in range(3)]
        preflight = client.options(OPEN, headers={**PREFLIGHT, "x-forwarded-for": "198.51.100.7"})
    assert all("x-ratelimit-limit" in r.headers for r in limited)
    assert not any("x-ratelimit-limit" in r.headers for r in internal)
    assert preflight.status_code == 200


def test_a_refusal_of_the_limiter_can_be_read_by_the_app():
    """The limiter sits inside the CORS of the published paths, as in an edge service."""
    class _Full:
        def check_request(self, *_args):
            return SimpleNamespace(allowed=False, policy_name="t", to_headers=lambda: {"Retry-After": "9"})

    from solace_security import rate_limit

    app = _app(_spec())
    original, rate_limit.build_rate_limiter = rate_limit.build_rate_limiter, lambda *_a, **_k: _Full()
    try:
        install_rate_limiting(app, _spec(rate_limited=True), force=True)
    finally:
        rate_limit.build_rate_limiter = original
    with TestClient(app) as client:
        refused = client.get(OPEN, headers={"Origin": APP_ORIGIN})
    assert (refused.status_code, refused.headers["access-control-allow-origin"]) == (429, APP_ORIGIN)


# --- the size of a body ----------------------------------------------------------------------------------------------


def test_a_published_path_has_its_own_body_limit():
    body = {"text": "x" * 600}
    with TestClient(_app(_spec(max_public_body_bytes=512))) as client:
        public, internal = client.post(OPEN, json=body), client.post(CLOSED, json=body)
        small = client.post(OPEN, json={"text": "x"})
    assert (public.status_code, public.json()["error"]["code"]) == (413, "REQUEST_TOO_LARGE")
    assert (internal.status_code, small.status_code) == (200, 200)


# --- unread bodies ---------------------------------------------------------------------------------------------------


class _Open:
    """A POST through ``app`` whose body is not finished until ``finish`` is called."""

    def __init__(self, app: FastAPI, path: str, *, address: str = "198.51.100.7", token: str | None = None) -> None:
        headers = [(b"content-type", b"application/json"), (b"x-forwarded-for", address.encode())]
        if token is not None:
            headers.append((b"authorization", f"Bearer {token}".encode()))
        self._chunks: asyncio.Queue = asyncio.Queue()
        self._chunks.put_nowait({"type": "http.request", "body": b'{"text": "', "more_body": True})
        self.messages: list[dict] = []
        scope = {"type": "http", "asgi": {"version": "3.0"}, "http_version": "1.1", "method": "POST", "scheme": "http",
                 "path": path, "raw_path": path.encode(), "query_string": b"", "root_path": "", "headers": headers,
                 "client": ("172.18.0.5", 50000), "server": ("probe", 80), "app": app}

        async def send(message):
            self.messages.append(message)

        self.task = asyncio.create_task(app(scope, self._chunks.get, send))

    async def settle(self) -> int | None:
        """The status of the answer, or None while the service still waits for the body."""
        await asyncio.wait({self.task}, timeout=0.05)
        return self.status

    @property
    def status(self) -> int | None:
        return next((m["status"] for m in self.messages if m["type"] == "http.response.start"), None)

    @property
    def headers(self) -> dict[str, str]:
        start = next(m for m in self.messages if m["type"] == "http.response.start")
        return {bytes(k).decode().lower(): bytes(v).decode() for k, v in start["headers"]}

    @property
    def body(self) -> dict:
        return json.loads(b"".join(m.get("body", b"") for m in self.messages if m["type"] == "http.response.body"))

    async def finish(self) -> int | None:
        self._chunks.put_nowait({"type": "http.request", "body": b'x"}', "more_body": False})
        await asyncio.wait_for(self.task, 5)
        return self.status

    async def leave(self) -> None:
        self._chunks.put_nowait({"type": "http.disconnect"})
        await asyncio.wait({self.task}, timeout=5)


@pytest.fixture
def tokens(monkeypatch):
    """``good-<user>`` is a valid access token, anything else is not."""
    class _Jwt:
        def read_access_token_claims(self, token):
            ok = token.startswith("good-")
            return SimpleNamespace(success=ok, user_id=token.removeprefix("good-") if ok else None)

    monkeypatch.setattr("solace_security.middleware._get_jwt_manager", lambda: _Jwt())


@pytest.fixture
def small(monkeypatch):
    """Two places for an address and three in all, so that the cases stay short."""
    monkeypatch.setattr(runtime_http, "MAX_UNREAD_BODIES_PER_ADDRESS", 2)
    monkeypatch.setattr(runtime_http, "MAX_UNREAD_ANONYMOUS_BYTES", 3 * 1000)


def _edge_app() -> FastAPI:
    return _app(_spec(service_name="user-service", edge=True, public_paths=(), max_request_body_bytes=1000))


def test_the_defaults_leave_room_for_a_clinic_and_bound_the_memory():
    assert runtime_http.MAX_UNREAD_BODIES_PER_ADDRESS == 16
    assert runtime_http.MAX_UNREAD_ANONYMOUS_BYTES == 64 * 1024 * 1024


@pytest.mark.parametrize("token", [None, "forged"])
async def test_an_address_holds_only_so_many_unread_bodies_without_a_valid_bearer(small, tokens, token):
    app = _edge_app()
    held = [_Open(app, CLOSED, token=token) for _ in range(2)]
    assert [await request.settle() for request in held] == [None, None]
    third = _Open(app, CLOSED, token=token)
    assert await third.settle() == 429
    assert third.body == {"error": {"code": "TOO_MANY_OPEN_REQUESTS", "message": third.body["error"]["message"],
                                    "request_id": third.headers["x-request-id"]}}
    assert third.headers["connection"] == "close" and int(third.headers["retry-after"]) > 0
    other = _Open(app, CLOSED, address="203.0.113.9", token=token)
    assert await other.settle() is None  # another address has places of its own
    assert [await request.finish() for request in (*held, other)] == [200, 200, 200]
    assert app.state.served == 3


async def test_a_place_is_free_again_when_the_body_is_read_or_the_client_left(small, tokens):
    app = _edge_app()
    first, second = _Open(app, CLOSED), _Open(app, CLOSED)
    await first.settle(), await second.settle()
    assert await first.finish() == 200
    await second.leave()
    again = [_Open(app, CLOSED) for _ in range(2)]
    assert [await request.settle() for request in again] == [None, None]
    assert [await request.finish() for request in again] == [200, 200]


async def test_many_addresses_together_are_bounded_too(small, tokens):
    app = _edge_app()
    held = [_Open(app, CLOSED, address=f"198.51.100.{i}") for i in range(3)]
    assert [await request.settle() for request in held] == [None] * 3
    fourth = _Open(app, CLOSED, address="198.51.100.200")
    assert await fourth.settle() == 429
    assert [await request.finish() for request in held] == [200] * 3


async def test_a_body_that_arrives_whole_needs_no_place(small, tokens):
    app = _edge_app()
    held = [_Open(app, CLOSED) for _ in range(2)]
    for request in held:
        await request.settle()
    with TestClient(app) as client:
        whole = client.post("/api/v1/auth/login", json={"text": "x"}, headers={"x-forwarded-for": "198.51.100.7"})
    assert whole.status_code == 200
    for request in held:
        await request.finish()


async def test_a_chat_message_with_a_valid_bearer_is_never_refused(small, tokens):
    """It can be a crisis message. A flood without a login must not hold it up, also not from the same address."""
    app = _edge_app()
    flood = [_Open(app, CHAT, address=f"198.51.100.{i % 2}") for i in range(3)]
    for request in flood:
        await request.settle()
    messages = [_Open(app, CHAT, address="198.51.100.0", token=f"good-{i}") for i in range(4)]
    assert [await message.settle() for message in messages] == [None] * 4
    assert [await message.finish() for message in messages] == [200] * 4
    for request in flood:
        await request.finish()


async def test_a_chat_message_without_a_valid_bearer_gets_its_usual_401(small, tokens):
    """The app then renews the token and sends the message again. A 429 would tell it to wait."""
    app = _edge_app()
    held = [_Open(app, CHAT) for _ in range(2)]
    for request in held:
        await request.settle()
    refused = _Open(app, CHAT, token="expired")
    assert await refused.settle() == 401
    assert refused.body["error"]["code"] == "UNAUTHORIZED" and refused.headers["www-authenticate"] == "Bearer"
    for request in held:
        await request.finish()


async def test_the_internal_paths_of_a_service_are_not_counted(small, tokens):
    app = _app(_spec(max_public_body_bytes=1000))
    held = [_Open(app, CLOSED) for _ in range(5)]
    assert [await request.settle() for request in held] == [None] * 5
    published = [_Open(app, OPEN) for _ in range(3)]
    assert [await request.settle() for request in published] == [None, None, 429]
    assert [await request.finish() for request in held + published[:2]] == [200] * 7


async def test_a_service_that_the_edge_does_not_publish_counts_nothing(small, tokens):
    app = _app(_spec(public_paths=(), max_request_body_bytes=1000))
    held = [_Open(app, CLOSED) for _ in range(5)]
    assert [await request.settle() for request in held] == [None] * 5
    assert [await request.finish() for request in held] == [200] * 5
