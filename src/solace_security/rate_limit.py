"""Rate-limiting middleware (REV-24 / API-2).

Rate limiting was entirely unimplemented: a complete RateLimiter (sliding window,
Redis-backed for prod) lived in infrastructure.api_gateway.rate_limiting but was wired
into no application, and nothing emitted 429 / Retry-After.

This module provides a reusable Starlette middleware that enforces per-caller request
limits and emits the standard ``X-RateLimit-*`` headers plus ``Retry-After`` on 429.

It stays decoupled from both the limiter implementation and the auth stack:

- ``limiter`` is any object exposing
  ``check_request(service_name, route_name, identifier) -> result`` where ``result``
  has ``.allowed: bool`` and ``.to_headers() -> dict[str, str]`` (the api_gateway
  ``RateLimiter``/``RateLimitResult`` satisfy this).
- Caller identity is produced by an injected ``principal_resolver``; the default keys
  on client IP so anonymous traffic is still bounded. Services that authenticate pass
  a resolver that returns a per-user identifier when a valid token is present.
- A limiter that raises (its backend is down) follows D-26: a path that
  ``auth_route_predicate`` claims answers 503 with ``Retry-After``, every other path is
  served. ``solace_rate_limit_backend_errors_total{service}`` counts each failure and one log
  line names the exception class only. A limiter that answers "not allowed" is still a 429.
- A flood must not look like such a failure. So a process also counts the callers of the auth and crisis-alert routes
  itself, and refuses the ones over their limit without asking Redis (``_CountedHere``, WS-13.F11).
- A 429 on a route that carries chat messages also holds the crisis resources (crisis-review
  F3): the message was refused unread, so it may be a crisis message. The service that owns the
  route can have it screened: ``set_refused_message_hook``.
- A route whose body holds several chat messages counts each of them against the limit of the chat:
  ``count_chat_messages``.

``install_rate_limiting(app, spec)`` is how a service gets all of this (IF-04): keyed on the
user of a signature-valid bearer or on the real client address behind Caddy
(``TRUSTED_PROXY_HOPS``), with the per-route limits of ``AUTH_ROUTE_LIMITS``, on shared Redis.
Auth routes that do not authenticate the bearer are keyed on the address whatever the token.
Of a service that the edge publishes only in part (``spec.public_paths``), only those paths are counted.
"""
from __future__ import annotations

import asyncio
import json
import math
import os
import time
from collections import OrderedDict
from collections.abc import Awaitable, Callable, Iterable, Mapping
from datetime import UTC, datetime, timedelta
from functools import partial
from types import MappingProxyType
from typing import TYPE_CHECKING, Any

import structlog
from prometheus_client import REGISTRY, Counter
from starlette.middleware import Middleware
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.middleware.cors import CORSMiddleware
from starlette.requests import ClientDisconnect, Request
from starlette.responses import JSONResponse, Response

from solace_clinical import crisis_resource_set, resolve_locale
from solace_security.production_guards import is_strict_environment

if TYPE_CHECKING:
    from fastapi import FastAPI

    from infrastructure.api_gateway.rate_limiting import RateLimiter
    from solace_infrastructure.runtime import ServiceRuntimeSpec

logger = structlog.get_logger(__name__)

PrincipalResolver = Callable[[Request], str]
# Reads the body of a refused request; None when it could not be read whole within the limits. It
# takes a smaller limit in bytes than the registered one.
RefusedBodyReader = Callable[..., Awaitable[bytes | None]]
# What to add to the 429 body of a refused chat message.
RefusedMessageHook = Callable[[Request, RefusedBodyReader], Awaitable[Mapping[str, Any] | None]]
# Told of a refused chat message whose hook failed.
RefusedMessageFailure = Callable[[Request], None]

# Paths that must never be rate limited: infra probes and the API docs UIs.
# Matched exactly (plus the Swagger oauth2-redirect helper) so a business route that
# merely starts with "/docs"/"/redoc" is NOT silently exempted.
_DEFAULT_EXEMPT: frozenset[str] = frozenset(
    {"/", "/health", "/ready", "/live", "/metrics", "/openapi.json",
     "/docs", "/redoc", "/docs/oauth2-redirect"}
)

TRUSTED_PROXY_HOPS_ENV = "TRUSTED_PROXY_HOPS"
OVERRIDES_ENV = "RATE_LIMIT_OVERRIDES_JSON"

# Requests per minute and caller on each named auth route.
AUTH_ROUTE_LIMITS: Mapping[str, int] = MappingProxyType(
    {
        "auth-login": 20,
        "auth-register": 10,
        "auth-refresh": 30,
        "auth-resend": 5,
        "auth-verify": 20,
        "auth-forgot": 5,
        "auth-reset": 10,
        "auth-reauth": 10,
        "auth-mfa": 10,
        "auth-oauth": 30,
        "auth-session": 30,
        "auth-password-change": 5,
    }
)

# The crisis-alert routes of notification-service that the edge publishes (WS-13.F11). They are no auth routes: with the
# backend down they stay open, so that an outage never keeps a clinician from an alert. The one-time links have a
# budget of their own, so that a flood of links leaves the clinicians who sign in at the same address alone.
CRISIS_ALERT_LIMITS: Mapping[str, int] = MappingProxyType({"crisis-alert-link": 60, "crisis-alert": 60})
_CRISIS_ALERTS = "/api/v1/notifications/crisis-alerts"
# With Redis down there is no sign-in either (D-26), so the links are all that a clinic without a login has: a process then
# allows each caller this many times the limit. Not before Redis has given no answer for some seconds, because a flood can
# make it look down for a moment.
CRISIS_ALERT_OUTAGE_FACTOR = 5
_OUTAGE_AFTER_SECONDS = 5.0
# Redis tells the end of a minute in whole seconds, so two answers about the same minute can differ by this much.
_SAME_MINUTE_SECONDS = 2.0
# Browsers ask for the CORS rules of these routes before a call. A caller gets this many answers a minute at once and the
# others late: refusing them would keep a clinician at the same address out.
PREFLIGHTS_PER_MINUTE = 60
# How long a 429 of those routes, or such a late answer, is held back. The crisis pager runs on the same event loop, and a
# flood that is answered at once sends the next request at once. The more are held, the longer, up to the second figure.
CRISIS_ALERT_REFUSAL_SECONDS = 2.0
CRISIS_ALERT_REFUSAL_SECONDS_AT_MOST = 6.0
# How many may wait, and how much memory they may take together: each one this much, and its headers. Without room for one
# more, the answer goes out at once. Each one also takes some 0.15 MB in Caddy, which waits for the answer even when the
# client has left. So the memory limit of Caddy in docker-compose.prod.yml has to go up with this number.
MAX_HELD_ANSWERS = 3000
MAX_HELD_REFUSAL_BYTES = 160 * 1024 * 1024
_HELD_REQUEST_BYTES = 32 * 1024
_HELD_HEADER_BYTES = 200  # for one header, besides its text
# The body of a request that is held is read and dropped, so it takes no memory. One that is longer than this is not held;
# the edge lets none through (max_size of the crisis-alert route in the Caddyfile).
_MAX_HELD_BODY_BYTES = 128 * 1024

_AUTH_PREFIX = "/api/v1/auth/"
_EXACT_ROUTES: Mapping[str, str] = MappingProxyType(
    {
        "/api/v1/auth/login": "auth-login",
        "/api/v1/auth/register": "auth-register",
        "/api/v1/auth/refresh": "auth-refresh",
        "/api/v1/auth/resend-verification": "auth-resend",
        "/api/v1/auth/verify-email": "auth-verify",
        "/api/v1/auth/password/forgot": "auth-forgot",
        "/api/v1/auth/password/reset": "auth-reset",
        "/api/v1/auth/reauth": "auth-reauth",
        "/api/v1/auth/logout": "auth-session",
        "/api/v1/auth/revoke-token": "auth-session",
        "/api/v1/users/me/password": "auth-password-change",
        # Sets a password with a one-time token from an e-mail, as the reset does.
        "/api/v1/users/account-setup": "auth-reset",
    }
)
_PREFIX_ROUTES: tuple[tuple[str, str], ...] = (
    ("/api/v1/auth/mfa/", "auth-mfa"),
    ("/api/v1/auth/oauth/", "auth-oauth"),
)
# The auth routes that authenticate the access token, so its user may pick the bucket. Every other
# auth route ignores the bearer: keyed on it, a caller would get one more bucket per token held.
_BEARER_AUTH_ROUTES: frozenset[str] = frozenset({"auth-password-change", "auth-reauth", "auth-session"})
_MFA_ENROLL_PREFIX = "/api/v1/auth/mfa/enroll/"

_CHAT_PATH = "/api/v1/orchestrator/chat"
_CHAT_ROUTE = "chat-message"
# Routes whose body holds what a user wrote.
_MESSAGE_PATHS: frozenset[str] = frozenset({_CHAT_PATH, "/api/v1/orchestrator/batch"})

# The longest one Redis command may hold a request, whichever client serves it (runtime.redis
# itself waits up to 5 s on a socket).
_REDIS_TIMEOUT_SECONDS = 0.5
_BACKEND_RETRY_AFTER_SECONDS = 5
# How long the messages of one body are counted, all together: one of them may be in a crisis.
_MESSAGE_COUNT_SECONDS = 1.0

# How long the body of a refused chat message is read, and how long its hook may hold the 429, the
# reading included.
_REFUSED_BODY_SECONDS = 10.0
_REFUSED_HOOK_SECONDS = 15.0
# A Content-Length with more digits than this is over any limit (int() of a very long one raises).
_MAX_LENGTH_DIGITS = 18


def _counter(name: str, documentation: str, labelnames: tuple[str, ...]) -> Any:
    """Create a counter on the default registry, or reuse the one an earlier import registered."""
    try:
        return Counter(name, documentation, labelnames)
    except ValueError:
        existing = getattr(REGISTRY, "_names_to_collectors", {}).get(name)
        if isinstance(existing, Counter) and tuple(getattr(existing, "_labelnames", ())) == labelnames:
            return existing
        raise


RATE_LIMIT_BACKEND_ERRORS = _counter(
    "solace_rate_limit_backend_errors_total",
    "Requests the rate limiter could not count because its backend failed, by service.",
    ("service",),
)


def _trusted_hops(environ: Mapping[str, str], *, strict: bool) -> int:
    raw = environ.get(TRUSTED_PROXY_HOPS_ENV, "").strip()
    if not raw:
        return 1 if strict else 0
    if not (raw.isascii() and raw.isdigit()):
        raise ValueError(f"{TRUSTED_PROXY_HOPS_ENV} must be an integer of 0 or more")
    return int(raw)


def resolve_trusted_proxy_hops(environ: Mapping[str, str] | None = None) -> int:
    """How many reverse proxies in front of this process may be believed about the caller.

    ``TRUSTED_PROXY_HOPS`` when it is set, else 1 in a strict environment (Caddy appends exactly
    one ``X-Forwarded-For`` hop) and 0 elsewhere (no proxy, so the header is the caller's own).

    Raises:
        ValueError: when ``TRUSTED_PROXY_HOPS`` is not an integer of 0 or more.
    """
    env = os.environ if environ is None else environ
    return _trusted_hops(env, strict=is_strict_environment(env.get("ENVIRONMENT", "development")))


def client_ip(request: Request, trusted_proxy_hops: int | None = None) -> str:
    """Resolve the caller IP for rate-limit keying.

    SECURITY: ``X-Forwarded-For`` is client-controlled and must not be trusted by
    default — trusting the leftmost value lets a caller rotate the header to mint a
    fresh limit bucket per request. So:

    - ``trusted_proxy_hops is None`` (default): use ``resolve_trusted_proxy_hops()``.
    - ``trusted_proxy_hops <= 0``: use the real socket peer
      (``request.client.host``) and ignore XFF entirely.
    - ``trusted_proxy_hops == n > 0``: the app sits behind exactly ``n`` trusted
      reverse proxies (e.g. Caddy), each of which appends one hop to XFF. The genuine
      client is then the entry ``n`` positions from the right; take it, falling back to
      the socket peer if the header is too short to trust.
    """
    if trusted_proxy_hops is None:
        trusted_proxy_hops = resolve_trusted_proxy_hops()
    if trusted_proxy_hops > 0:
        # Every header line counts, in order: a proxy may append its hop as a second line.
        forwarded = ",".join(request.headers.getlist("x-forwarded-for"))
        hops = [h.strip() for h in forwarded.split(",") if h.strip()]
        if len(hops) >= trusted_proxy_hops:
            return hops[-trusted_proxy_hops]
    if request.client:
        return request.client.host
    return "unknown"


def _default_principal(request: Request, trusted_proxy_hops: int | None = None) -> str:
    return f"ip:{client_ip(request, trusted_proxy_hops)}"


def is_below(path: str, prefixes: Iterable[str]) -> bool:
    """Whether ``path`` is one of ``prefixes`` or below one: ``/a`` stands for ``/a`` and ``/a/b``, not for ``/ab``."""
    return any(path == prefix or path.startswith(f"{prefix}/") for prefix in prefixes)


def is_preflight(request: Request) -> bool:
    """Whether a browser asks for the CORS rules. ``CORSMiddleware`` answers exactly these itself."""
    headers = request.headers
    return request.method == "OPTIONS" and "origin" in headers and "access-control-request-method" in headers


class _CountedHere:
    """What this process has counted itself, for the routes in ``limits``.

    One address with some thousand open requests keeps the event loop so busy that Redis seems not to answer in time.
    The limiter then failed as in an outage: it let the flood on to the crisis alerts, and answered sign-ins with 503.
    So a caller who has used up the limit in this process is refused before Redis is asked. With Redis down for a while, the
    crisis-alert routes, which stay open, have a higher limit (``CRISIS_ALERT_OUTAGE_FACTOR``); an auth route is closed then,
    and what it refuses does not count.

    Chat messages are never counted here: with Redis down they are all served, because one can be a crisis message.
    """

    MAX_CALLERS = 100_000

    def __init__(self, limits: Mapping[str, int]) -> None:
        self._limits = limits
        # (route, caller) to the end of its minute, which is that of Redis once it has answered, and its count
        self._minutes: OrderedDict[tuple[str | None, str], tuple[float, int]] = OrderedDict()
        self._failing_since: float | None = None  # the first failure of Redis after its last answer

    def refusal(self, route: str | None, identifier: str) -> Any | None:
        """Count one request. None within the limit."""
        limit = self._limits.get(route) if route is not None else None
        if limit is None:
            return None
        now, key = time.monotonic(), (route, identifier)
        while self._minutes and (next(iter(self._minutes.values()))[0] <= now or len(self._minutes) > self.MAX_CALLERS):
            self._minutes.popitem(last=False)
        ends, count = self._minutes.get(key, (0.0, 0))
        if ends <= now:
            ends, count = now + 60.0, 0
        if (route in CRISIS_ALERT_LIMITS and self._failing_since is not None
                and now - self._failing_since >= _OUTAGE_AFTER_SECONDS):
            limit *= CRISIS_ALERT_OUTAGE_FACTOR  # Redis is still asked each time, and its answer ends this
        if count < limit:
            self._minutes[key] = ends, count + 1
            return None
        from infrastructure.api_gateway.rate_limiting import RateLimitResult

        return RateLimitResult(allowed=False, remaining=0, limit=limit, retry_after=math.ceil(ends - now),
                               reset_at=datetime.now(UTC) + timedelta(seconds=ends - now), policy_name=_policy_name(str(route)))

    def answered(self, route: str | None, identifier: str, result: Any) -> None:
        """Take over the minute of Redis, and its refusal: other processes count there too.

        The minute here can end up to a second after that of Redis. A request in that second gets the answer of the next
        minute, which has a count of its own: with the old one the count would run on from minute to minute.
        """
        self._failing_since = None
        minute = self._minutes.get((route, identifier))
        if minute is None:
            return
        ends, count = time.monotonic() + (result.reset_at - datetime.now(UTC)).total_seconds(), minute[1]
        if not result.allowed:
            count = self._limits[str(route)]
        elif result.policy_name != _policy_name(str(route)):
            return  # the general limit has less left: its minute and its count are not those of the route
        elif ends > minute[0] + _SAME_MINUTE_SECONDS:
            count = result.limit - result.remaining
        self._minutes[route, identifier] = ends, count

    def not_answered(self, route: str | None, identifier: str) -> None:
        if self._failing_since is None:
            self._failing_since = time.monotonic()
        minute = self._minutes.get((route, identifier))
        if minute is not None and route in AUTH_ROUTE_LIMITS:
            self._minutes[route, identifier] = minute[0], max(0, minute[1] - 1)


class _RefusalLines:
    """One log line a second for the refusals of the crisis-alert routes. The lines took nine tenths of the time of a refusal,
    which in a flood is the time of the crisis pager."""

    def __init__(self) -> None:
        self._last, self._refusals = -math.inf, 0

    def due(self) -> int:
        """How many refusals the line stands for that is due now. 0: none is."""
        self._refusals += 1
        now = time.monotonic()
        if now - self._last < 1.0:
            return 0
        self._last, refusals, self._refusals = now, self._refusals, 0
        return refusals


class _HeldAnswers:
    """The answers that wait before they go out, so that a flood leaves the crisis pager its time."""

    def __init__(self) -> None:
        self._count = self._bytes = 0

    async def wait(self, request: Request) -> bool:
        """Wait while there is room for it. False: at once, or with a body that has not ended, so the connection should close."""
        size = _HELD_REQUEST_BYTES + sum(_HELD_HEADER_BYTES + 2 * (len(name) + len(value)) for name, value in request.scope["headers"])
        if self._count >= MAX_HELD_ANSWERS or self._bytes + size > MAX_HELD_REFUSAL_BYTES or _declared_size(request) > _MAX_HELD_BODY_BYTES:
            return False
        longer = CRISIS_ALERT_REFUSAL_SECONDS_AT_MOST - CRISIS_ALERT_REFUSAL_SECONDS
        seconds = CRISIS_ALERT_REFUSAL_SECONDS + longer * self._count / MAX_HELD_ANSWERS
        self._count += 1
        self._bytes += size
        whole = False
        try:
            async with asyncio.timeout(seconds):
                whole = await _drop_body(request)
                if whole:
                    await asyncio.sleep(seconds)
        except (TimeoutError, ClientDisconnect):
            pass
        finally:
            self._count -= 1
            self._bytes -= size
        return whole


async def _drop_body(request: Request) -> bool:
    """Read the body and keep nothing of it, so that the server does not hold it in memory. False: it is too long."""
    size = 0
    async for chunk in request.stream():
        size += len(chunk)
        if size > _MAX_HELD_BODY_BYTES:
            return False
    return True


class RateLimitMiddleware(BaseHTTPMiddleware):
    """Enforce per-caller request limits and surface Retry-After on 429."""

    def __init__(
        self,
        app: Any,
        *,
        limiter: Any,
        service_name: str,
        principal_resolver: PrincipalResolver | None = None,
        exempt_paths: Iterable[str] | None = None,
        trusted_proxy_hops: int | None = None,
        route_resolver: Callable[[Request], str | None] | None = None,
        auth_route_predicate: Callable[[str], bool] | None = None,
        only_paths: tuple[str, ...] = (),
        limits_here: Mapping[str, int] = MappingProxyType({}),
        held: _HeldAnswers | None = None,
    ) -> None:
        super().__init__(app)
        self._limiter = limiter
        self._service_name = service_name
        # Resolved here, so a malformed TRUSTED_PROXY_HOPS stops the app from starting instead of
        # failing requests.
        self._trusted_proxy_hops = (
            resolve_trusted_proxy_hops() if trusted_proxy_hops is None else trusted_proxy_hops
        )
        self._resolve_principal = principal_resolver or self._default_principal
        self._route_resolver = route_resolver
        self._auth_route_predicate = auth_route_predicate
        self._exempt = frozenset(exempt_paths) if exempt_paths is not None else _DEFAULT_EXEMPT
        self._only_paths = only_paths
        self._here = _CountedHere(limits_here)
        self._held = held or _HeldAnswers()
        self._lines = _RefusalLines()

    def _default_principal(self, request: Request) -> str:
        return _default_principal(request, self._trusted_proxy_hops)

    def _is_exempt(self, path: str) -> bool:
        return path in self._exempt or bool(self._only_paths and not is_below(path, self._only_paths))

    async def dispatch(
        self, request: Request, call_next: Callable[[Request], Awaitable[Response]]
    ) -> Response:
        # Preflight and infra/doc paths bypass limiting entirely. Any other OPTIONS is a request like all others.
        if is_preflight(request) or self._is_exempt(request.url.path):
            return await call_next(request)

        try:
            identifier = self._resolve_principal(request)
        except Exception:
            # Identity resolution must never take down a request; degrade to IP.
            identifier = self._default_principal(request)

        route_name = self._route_resolver(request) if self._route_resolver else None
        try:
            result = self._here.refusal(route_name, identifier)
            if result is None:
                result = await self._check(self._service_name, route_name, identifier)
                self._here.answered(route_name, identifier, result)
        except Exception as exc:
            self._here.not_answered(route_name, identifier)
            return await self._backend_unavailable(exc, request, call_next)

        if not result.allowed:
            counted = {"refusals": self._lines.due()} if route_name in CRISIS_ALERT_LIMITS else {}
            if counted.get("refusals") == 0:
                request.state.quiet = True  # no access line either
            else:
                self._log_exceeded(result, route_name, request.method, identifier, **counted)
            headers = result.to_headers()
            if route_name in CRISIS_ALERT_LIMITS and not await self._held.wait(request):
                # So that the server does not read the rest of the body, and a flood without room has to connect again.
                headers["Connection"] = "close"
            return await self._refuse(request, headers)

        if route_name is None and carries_messages(request.url.path):
            setattr(request.state, _MESSAGE_COUNT_STATE, partial(self._count_messages, identifier, request.method))
        response = await call_next(request)
        for key, value in result.to_headers().items():
            response.headers[key] = value
        return response

    async def _check(self, service_name: str | None, route_name: str | None, identifier: str) -> Any:
        """Count one use. Prefers the async path, so that a Redis-backed limiter enforces shared,
        cross-instance limits (atomic INCR), to the sync in-memory one."""
        if hasattr(self._limiter, "check_request_async"):
            return await self._limiter.check_request_async(service_name, route_name, identifier)
        return self._limiter.check_request(service_name, route_name, identifier)

    async def _count_messages(self, identifier: str, method: str, messages: int) -> int:
        """How many of ``messages`` the limit of the chat still allows; all of the rest while its
        backend is down (D-26)."""
        try:
            async with asyncio.timeout(_MESSAGE_COUNT_SECONDS):
                for allowed in range(messages):
                    result = await self._check(None, _CHAT_ROUTE, identifier)
                    if not result.allowed:
                        self._log_exceeded(result, _CHAT_ROUTE, method, identifier)
                        return allowed
        except Exception as exc:
            self._note_backend_error(exc, auth_route=False)
        return messages

    def _log_exceeded(
        self, result: Any, route_name: str | None, method: str, identifier: str, **counted: int
    ) -> None:
        """Neither the key nor the path: one is a user or an address, the other can hold an id."""
        kind = identifier.partition(":")[0]
        logger.warning(
            "rate_limit_exceeded",
            service=self._service_name,
            policy=getattr(result, "policy_name", None),
            route=route_name,
            method=method,
            principal=kind if kind in ("user", "ip") else "other",
            **counted,
        )

    def _note_backend_error(self, exc: Exception, *, auth_route: bool) -> None:
        """Only the exception class is logged: never the key, IP, user or text."""
        RATE_LIMIT_BACKEND_ERRORS.labels(service=self._service_name).inc()
        logger.warning(
            "rate_limit_backend_unavailable",
            service=self._service_name,
            error_type=type(exc).__name__,
            auth_route=auth_route,
        )

    async def _refuse(self, request: Request, headers: Mapping[str, str]) -> Response:
        """The 429. The hook for a refused chat message may add to its body, but never change or stop it."""
        body = _over_limit_body(request.url.path, getattr(request.state, _LOCALE_STATE, None))
        app = request.scope.get("app")
        registered = getattr(app.state, _REFUSED_HOOK_STATE, None) if app is not None else None
        if registered is not None and request.method == "POST" and carries_messages(request.url.path):
            hook, max_body_bytes, on_failure = registered

            async def read_body(limit: int = max_body_bytes) -> bytes | None:
                return await _read_refused_body(request, min(limit, max_body_bytes))

            try:
                async with asyncio.timeout(_REFUSED_HOOK_SECONDS):
                    added = await hook(request, read_body)
                return JSONResponse({**(added or {}), **body}, status_code=429, headers=headers)
            except Exception as exc:
                # Critical: it may have been a crisis message that now pages nobody. The class only,
                # because the text can quote the message.
                logger.critical(
                    "rate_limit_refused_message_not_screened",
                    service=self._service_name,
                    error_type=type(exc).__name__,
                )
                _tell(on_failure, request)
        return JSONResponse(body, status_code=429, headers=headers)

    async def _backend_unavailable(
        self, exc: Exception, request: Request, call_next: Callable[[Request], Awaitable[Response]]
    ) -> Response:
        """D-26: auth routes fail closed (503), every other route is served.

        Chat stays open (WS111-CRI-1): a Redis failover or blip must not take a crisis message
        down with it.
        """
        # A middleware mounted by hand, without a predicate, has no auth routes to protect.
        is_auth_route = self._auth_route_predicate
        auth_route = is_auth_route is not None and is_auth_route(request.url.path)
        self._note_backend_error(exc, auth_route=auth_route)
        if not auth_route:
            return await call_next(request)
        return JSONResponse(
            status_code=503,
            content={
                "error": {
                    "code": "RATE_LIMIT_UNAVAILABLE",
                    "message": "Authentication is temporarily unavailable. Please retry shortly.",
                }
            },
            headers={"Retry-After": str(_BACKEND_RETRY_AFTER_SECONDS)},
        )


_REFUSED_HOOK_STATE = "refused_message_hook"
_PREFLIGHTS_STATE = "rate_limit_preflights"
_PREFLIGHT_ROUTE = "crisis-alert-preflight"
# On the state of a request: the ``loc`` claim of the token that the limiter has verified for it.
_LOCALE_STATE = "rate_limit_locale"
# The same: counts messages of its caller against the limit of the chat.
_MESSAGE_COUNT_STATE = "rate_limit_count_messages"


async def count_chat_messages(request: Request, messages: int) -> int:
    """How many of the ``messages`` in the body of ``request`` its caller may still send this minute.

    For a route that takes several chat messages in one request, which the limiter has counted as one
    request only. Each message counts like one to the chat route. The service screens those that are
    over the limit, like every refused message. Without a mounted limiter all are allowed.
    """
    count = getattr(request.state, _MESSAGE_COUNT_STATE, None)
    return messages if count is None else await count(messages)


class _Preflights:
    """The preflights of the crisis-alert routes, which the CORS middleware answers outside the limiter."""

    def __init__(self, address_of: PrincipalResolver, held: _HeldAnswers) -> None:
        self._address_of, self._held = address_of, held
        self._here = _CountedHere({_PREFLIGHT_ROUTE: PREFLIGHTS_PER_MINUTE})

    async def wait(self, request: Request) -> None:
        if self._here.refusal(_PREFLIGHT_ROUTE, self._address_of(request)) is not None:
            await self._held.wait(request)


async def hold_preflight(request: Request) -> None:
    """Called before a preflight of a crisis-alert route is answered: one of too many from its address waits."""
    app = request.scope.get("app")
    preflights = getattr(app.state, _PREFLIGHTS_STATE, None) if app is not None else None
    if preflights is not None and is_preflight(request):
        await preflights.wait(request)


def set_refused_message_hook(
    app: FastAPI,
    hook: RefusedMessageHook,
    *,
    max_body_bytes: int,
    on_failure: RefusedMessageFailure | None = None,
) -> None:
    """Call ``hook`` once for every chat message of ``app`` that the rate limiter refuses.

    It gets the request, on which nothing has authenticated the caller yet, and a function that
    reads the body: at most ``max_body_bytes`` of it, or fewer when the hook passes a limit, for a
    limited time. The keys it returns are added to the 429; they cannot replace the error or the
    crisis resources. Whatever happens in the hook, the 429 is sent: a hook that raises or takes
    too long is logged as critical. That line names nobody: ``on_failure`` then gets the request, so that
    the service can keep whose message it was. It must not block, because the 429 waits for it.

    One body is bounded here, the number of them is not: nothing else limits a caller who is
    already over the limit, so a hook that keeps bodies or starts work must bound both itself.
    """
    setattr(app.state, _REFUSED_HOOK_STATE, (hook, max_body_bytes, on_failure))


def _tell(on_failure: RefusedMessageFailure | None, request: Request) -> None:
    """Call ``on_failure``. Never raises: the 429 does not depend on it."""
    if on_failure is None:
        return
    try:
        on_failure(request)
    except Exception as exc:
        logger.error("rate_limit_refused_message_not_noted", error_type=type(exc).__name__)


def _declared_size(request: Request) -> int:
    declared = request.headers.get("content-length", "")
    return int(declared[:_MAX_LENGTH_DIGITS]) if declared.isascii() and declared.isdigit() else 0


async def _read_refused_body(request: Request, max_body_bytes: int) -> bytes | None:
    """The body of a refused request, or None when it is too large, too slow or cut off.

    The limiter runs outside the runtime's body limit, so the size is checked here too.
    """
    declared_size = _declared_size(request)
    chunks: list[bytes] = []
    size = 0
    reason = "too_large" if declared_size > max_body_bytes else None
    if reason is None:
        try:
            async with asyncio.timeout(_REFUSED_BODY_SECONDS):
                async for chunk in request.stream():
                    size += len(chunk)
                    if size > max_body_bytes:
                        reason = "too_large"
                        break
                    chunks.append(chunk)
        except TimeoutError:
            reason = "timeout"
        except ClientDisconnect:
            reason = "client_left"
    if reason is None:
        return b"".join(chunks)
    logger.warning("rate_limit_refused_body_not_read", reason=reason)
    return None


def carries_messages(path: str) -> bool:
    """Whether the body of a request to ``path`` holds what a user wrote, so that it can be a crisis message."""
    return path.rstrip("/") in _MESSAGE_PATHS


def _over_limit_body(path: str, locale: str | None = None) -> dict[str, Any]:
    """The 429 body, with the crisis resources on a route that carries chat messages.

    They are there whatever the message says, and follow ``locale``, the raw ``loc`` claim of the
    caller's token (D-29); without one they are the en-US ones. The IF-06 ``crisis`` object, with
    the level, comes from the hook (``set_refused_message_hook``).
    """
    body: dict[str, Any] = {
        "error": {"code": "RATE_LIMIT_EXCEEDED", "message": "Too many requests. Please retry later."}
    }
    if carries_messages(path):
        served = crisis_resource_set(resolve_locale(locale))
        body["crisis_resources"] = list(served.resources)
        body["resources_version"] = served.version
    return body


def classify_route(path: str) -> tuple[str | None, bool]:
    """The rate-limit route name of ``path`` (None: no limit of its own) and whether it is an auth route.

    Every path under ``/api/v1/auth/`` is an auth route, named or not, so a new one fails closed
    on a backend outage before anyone gives it a limit.
    """
    path = path.rstrip("/")
    name = _EXACT_ROUTES.get(path)
    if name is None:
        name = next((route for prefix, route in _PREFIX_ROUTES if path.startswith(prefix)), None)
    if name is not None:
        return name, True
    if path == _CHAT_PATH:
        return _CHAT_ROUTE, False
    if path.startswith(f"{_CRISIS_ALERTS}/ack/"):
        return "crisis-alert-link", False
    if is_below(path, (_CRISIS_ALERTS,)):
        return "crisis-alert", False
    return None, path.startswith(_AUTH_PREFIX)


def _limit_overrides() -> dict[str, int]:
    """``RATE_LIMIT_OVERRIDES_JSON`` as route name to per-minute limit; empty when unset.

    Raises:
        ValueError: when it is not a JSON object of known route names to integers of 1 or more. A
            misspelt route would otherwise leave the limit it was meant to change in place.
    """
    raw = os.environ.get(OVERRIDES_ENV, "").strip()
    if not raw:
        return {}
    try:
        overrides = json.loads(raw)
    except ValueError as exc:
        raise ValueError(f"{OVERRIDES_ENV} is not valid JSON") from exc
    if not isinstance(overrides, dict):
        raise ValueError(f"{OVERRIDES_ENV} must be a JSON object of route name to per-minute limit")
    for route, limit in overrides.items():
        if route not in AUTH_ROUTE_LIMITS and route not in CRISIS_ALERT_LIMITS and route != _CHAT_ROUTE:
            raise ValueError(f"{OVERRIDES_ENV} names an unknown route: {route!r}")
        if isinstance(limit, bool) or not isinstance(limit, int) or limit < 1:
            raise ValueError(f"{OVERRIDES_ENV} needs an integer of 1 or more for {route!r}")
    return overrides


def _policy_name(route: str) -> str:
    return {_CHAT_ROUTE: "chat-per-user", "auth-login": "auth-per-ip"}.get(route, f"{route}-per-client")


def build_rate_limiter(service_name: str, *, redis_client: Any | None) -> RateLimiter:
    """The shared limiter plus one policy per named auth or crisis-alert route, with the operator's overrides.

    A route that already has a policy keeps it and only its limit changes: a second policy on the
    same route would let the stricter of the two win, whatever the override says.

    Raises:
        ValueError: when ``RATE_LIMIT_OVERRIDES_JSON`` is malformed.
        RuntimeError: in a strict environment without ``redis_client``.
    """
    from infrastructure.api_gateway.rate_limiting import (
        RateLimitPolicy,
        RateLimitScope,
        RateLimitWindow,
        create_solace_rate_limiter,
    )

    overrides = _limit_overrides()
    limiter = create_solace_rate_limiter(redis_client=redis_client)
    for route, limit in {**AUTH_ROUTE_LIMITS, **CRISIS_ALERT_LIMITS, **overrides}.items():
        policy = limiter.get_policy(_policy_name(route))
        if policy is not None:
            policy.limit = limit
            continue
        limiter.add_policy(
            RateLimitPolicy(
                name=_policy_name(route),
                limit=limit,
                window=RateLimitWindow.MINUTE,
                scope=RateLimitScope.IP,
                route_name=route,
                tags=["solace", "auth" if route in AUTH_ROUTE_LIMITS else "crisis"],
            )
        )
    if overrides:
        logger.info("rate_limit_overrides_applied", service=service_name, routes=sorted(overrides))
    return limiter


class _LimiterRedis:
    """The two commands the limiter needs, on the Redis client that is right at request time.

    The middleware is mounted before the lifespan runs, so the client is chosen per call: the one
    the caller passed, else the runtime's (``app.state.runtime.redis``), else one client of its own
    on ``REDIS_URL``, opened on first use and closed by the runtime. The last case is a service
    without ``uses_redis``, or a development boot whose Redis was down.
    """

    def __init__(self, app: FastAPI, *, client: Any | None, url: str) -> None:
        self._app = app
        self._client = client
        self._url = url
        self._own: Any | None = None

    def _current(self) -> Any:
        if self._client is not None:
            return self._client
        runtime = getattr(self._app.state, "runtime", None)
        shared = getattr(runtime, "redis", None)
        if shared is not None:
            return shared
        if self._own is None:
            import redis.asyncio as redis_asyncio

            self._own = redis_asyncio.from_url(
                self._url,
                socket_timeout=_REDIS_TIMEOUT_SECONDS,
                socket_connect_timeout=_REDIS_TIMEOUT_SECONDS,
            )
            if runtime is not None:
                runtime.register_shutdown("rate_limit_redis", self._close_own)
        return self._own

    async def _close_own(self) -> None:
        own, self._own = self._own, None
        if own is not None:
            await own.aclose()

    async def eval(self, *args: Any) -> Any:
        return await asyncio.wait_for(self._current().eval(*args), _REDIS_TIMEOUT_SECONDS)

    async def ttl(self, *args: Any) -> Any:
        return await asyncio.wait_for(self._current().ttl(*args), _REDIS_TIMEOUT_SECONDS)


def _ignores_bearer(path: str) -> bool:
    """Whether ``path`` is an auth route, or the link of a crisis alert, that does not authenticate the access token.

    An auth route nobody has listed counts as one, so a new route starts on the address.
    """
    route, is_auth = classify_route(path)
    if route == "crisis-alert-link":
        return True
    return is_auth and route not in _BEARER_AUTH_ROUTES and not path.startswith(_MFA_ENROLL_PREFIX)


def _valid_bearer(request: Request) -> Any | None:
    """The validation result of a signature-valid access token of the request, else None."""
    scheme, _, token = request.headers.get("authorization", "").partition(" ")
    if scheme.lower() == "bearer" and token.strip():
        try:
            from solace_security.middleware import _get_jwt_manager

            result = _get_jwt_manager().read_access_token_claims(token.strip())
            if result.success and result.user_id:
                return result
        except Exception as exc:
            logger.debug("rate_limit_bearer_unusable", error_type=type(exc).__name__)
    return None


def has_valid_bearer(request: Request) -> bool:
    """Whether the request brings a signature-valid access token. The route still authenticates."""
    return _valid_bearer(request) is not None


def _user_or_ip(trusted_proxy_hops: int) -> PrincipalResolver:
    """``user:<sub>`` for a signature-valid access token, else ``ip:<client address>``.

    An auth route that does not authenticate the bearer is always keyed on the address. This only
    picks a bucket: the route still authenticates, with its revocation check. A forged or expired
    token falls back to the address, so it cannot spend another user's budget. The locale of a good
    token is kept for the 429 (D-29), so that nobody has to verify the token again.
    """

    def resolve(request: Request) -> str:
        if _ignores_bearer(request.url.path):
            return _default_principal(request, trusted_proxy_hops)
        result = _valid_bearer(request)
        if result is None:
            return _default_principal(request, trusted_proxy_hops)
        setattr(request.state, _LOCALE_STATE, getattr(getattr(result, "payload", None), "loc", None))
        return f"user:{result.user_id}"

    return resolve


def _is_strict(spec: ServiceRuntimeSpec) -> bool:
    return any(is_strict_environment(env) for env in (spec.environment, os.environ.get("ENVIRONMENT", "development")))


def address_of(spec: ServiceRuntimeSpec) -> PrincipalResolver:
    """The client address of a request to the service of ``spec``, as its limiter sees it.

    Raises:
        ValueError: when ``TRUSTED_PROXY_HOPS`` is malformed.
    """
    return partial(client_ip, trusted_proxy_hops=_trusted_hops(os.environ, strict=_is_strict(spec)))


def _insert_inside_cors(app: FastAPI, middleware: Middleware) -> None:
    """Mount ``middleware`` outermost, but inside any CORS middleware that is already there.

    A 429 or 503 then carries the CORS headers a browser needs to read it, and a preflight never
    reaches the limiter (W142-SPE-1). ``app.user_middleware`` lists the outermost first.
    """
    if app.middleware_stack is not None:
        raise RuntimeError("install_rate_limiting must be called before the application starts")
    cors = [index for index, entry in enumerate(app.user_middleware)
            if isinstance(entry.cls, type) and issubclass(entry.cls, CORSMiddleware)]
    app.user_middleware.insert(cors[-1] + 1 if cors else 0, middleware)


def install_rate_limiting(
    app: FastAPI, spec: ServiceRuntimeSpec, *, force: bool = False, redis_client: Any | None = None
) -> None:
    """Mount the service's rate limiter (IF-04, D-26).

    Callers are keyed on the user of a signature-valid bearer, else on the client address behind the
    trusted proxies; login and the other auth routes that ignore the bearer, always on the address.
    Counts live in Redis: ``redis_client``, else ``runtime.redis``, else a lazy client on
    ``REDIS_URL``. Development and test without Redis count in process memory and warn.

    Unless ``force``, nothing is mounted when the environment (the spec's or ``ENVIRONMENT``) starts
    with ``test`` and neither is strict, so suites that share a module-level app do not share counters.

    Raises:
        RuntimeError: in a strict environment without ``redis_client`` and ``REDIS_URL``.
        ValueError: when ``TRUSTED_PROXY_HOPS`` or ``RATE_LIMIT_OVERRIDES_JSON`` is malformed.
    """
    environments = (spec.environment, os.environ.get("ENVIRONMENT", "development"))
    strict = _is_strict(spec)
    if not force and not strict and any(env.strip().lower().startswith("test") for env in environments):
        return

    url = os.environ.get("REDIS_URL", "").strip()
    backend = None
    if redis_client is not None or url:
        backend = _LimiterRedis(app, client=redis_client, url=url)
    elif strict:
        raise RuntimeError("REDIS_URL is required for rate limiting in strict environments")
    else:
        logger.warning("rate_limit_in_memory_store", service=spec.service_name)

    hops = _trusted_hops(os.environ, strict=strict)
    limits = {**AUTH_ROUTE_LIMITS, **CRISIS_ALERT_LIMITS, **_limit_overrides()} if backend is not None else {}
    limits.pop(_CHAT_ROUTE, None)
    held = _HeldAnswers()
    if getattr(spec, "public_paths", ()):
        setattr(app.state, _PREFLIGHTS_STATE, _Preflights(partial(client_ip, trusted_proxy_hops=hops), held))
    _insert_inside_cors(
        app,
        Middleware(
            RateLimitMiddleware,
            limiter=build_rate_limiter(spec.service_name, redis_client=backend),
            service_name=spec.service_name,
            principal_resolver=_user_or_ip(hops),
            trusted_proxy_hops=hops,
            route_resolver=lambda request: classify_route(request.url.path)[0],
            auth_route_predicate=lambda path: classify_route(path)[1],
            only_paths=getattr(spec, "public_paths", ()),  # empty for an edge service: all of it counts
            limits_here=limits,
            held=held,
        ),
    )
    logger.info(
        "rate_limiting_enabled",
        service=spec.service_name,
        trusted_proxy_hops=hops,
        redis_backed=backend is not None,
    )
