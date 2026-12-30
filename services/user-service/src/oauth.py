"""REV-22: Google OAuth 2.0 sign-in endpoints for the user-service (config-gated).

This is the *flow* layer on top of the already-landed C.3b primitives in
``src/infrastructure/oauth_google.py`` (authorization-URL builder, PKCE, token
exchange, and the RS256 id_token SIGNATURE verifier on a cached JWKS). It exposes four routes:

    GET /api/v1/auth/oauth/google/start?redirect_uri=
        Check ``redirect_uri`` against the allow-list, generate a CSRF ``state``, a nonce and a
        PKCE verifier/challenge (S256), persist them server-side under a short TTL, bind them to
        the browser by a cookie, then redirect the browser to Google's consent screen.

    GET /api/v1/auth/oauth/google/callback
        Validate ``state`` and the cookie (single-use), exchange the authorization ``code`` at
        Google's token endpoint (injectable HTTP client), VERIFY the id_token via the existing
        verifier, then find the account of the Google SUBJECT, or create one for a new address, and
        redirect the browser to the app's ``redirect_uri`` with a one-time ``code``, or with an
        ``error`` (MVP-104, MVP-223). An account that only has the same address is left as it is:
        the answer is ``account_link_required`` with a ``link_code`` (MVP-102).

    POST /api/v1/auth/oauth/google/exchange
        Take the one-time code and mint the normal Solace access + refresh tokens. Tokens are
        only ever in this answer: no URL, history entry or proxy log holds them.

    POST /api/v1/auth/oauth/google/link
        Take the ``link_code`` and the account's password, link the Google subject to the account
        and mint the same tokens. A new password ends every link and every code of before it (WS-08.F5).

CONFIG-GATE: all routes are inert (HTTP 404) unless Google OAuth is configured
(``GOOGLE_OAUTH_CLIENT_ID`` + ``GOOGLE_OAUTH_CLIENT_SECRET``). The routes are
always *registered* but resolve ``oauth_settings`` from app state at request
time; when that is ``None`` they 404, so existing suites and the frontend
"do-not-integrate-yet" posture are unaffected. Default = disabled.
"""
from __future__ import annotations

import asyncio
import contextlib
import functools
import hashlib
import hmac
import inspect
import json
import os
import re
import secrets
import time
from dataclasses import asdict, dataclass
from typing import Any, AsyncIterator, Awaitable, Callable, Literal
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit
from uuid import UUID

import structlog
from fastapi import APIRouter, Depends, HTTPException, Request, status
from fastapi.responses import RedirectResponse
from pydantic import BaseModel, Field

from solace_security.audit import AuditEventType, AuditOutcome
from solace_security.audit_runtime import bounded

from .api import TokenResponse
from .api_deps import identity_backend_or_503, in_strict_environment, no_store, request_ip
from .auth import (
    SignInProgress,
    audit_auth_event,
    audit_login_refused,
    audit_wrong_password,
    audited_sign_in,
    issue_token_pair,
    open_session,
)
from .domain.entities import normalize_email
from .domain.service import NOT_ADMITTED
from .domain.value_objects import DISPLAY_NAME_MAX_LENGTH, AccountStatus, clean_display_name
from .infrastructure.jwt_service import identity_backend, password_mark
from .infrastructure.oauth_account_repository import OAuthSubjectAlreadyLinked
from .infrastructure.oauth_google import (
    GOOGLE_AUTH_URL,
    GOOGLE_ISSUER,
    GOOGLE_JWKS_URL,
    GOOGLE_TOKEN_URL,
    EmailNotVerified,
    GoogleIdentity,
    GoogleOAuthSettings,
    build_authorization_url,
    exchange_code_for_tokens,
    verify_id_token_async,
)
from .infrastructure.repository import EntityNotFoundError, ExternalIdentity
from .mfa import SignInResponse, audit_step, step_up, step_up_since

logger = structlog.get_logger(__name__)

# How long a pending authorization (state + PKCE verifier) may live before the
# callback must be received. Short by design: the round trip is interactive.
OAUTH_STATE_TTL_SECONDS = 600

# How long the app has to exchange the one-time code. It sits in a URL, so it is short.
OAUTH_CODE_TTL_SECONDS = 60

# How long the user has to type the password that proves an account before it is linked.
OAUTH_LINK_CODE_TTL_SECONDS = 300

# The cookie that binds a pending authorization to the browser that started it (MVP-223).
OAUTH_STATE_COOKIE = "solace_oauth_state"
_COOKIE_PATH = "/api/v1/auth/oauth/google"

# The ``action`` of the audit rows (MVP-347).
_START = "GET /api/v1/auth/oauth/google/start"
_CALLBACK = "GET /api/v1/auth/oauth/google/callback"
_EXCHANGE = "POST /api/v1/auth/oauth/google/exchange"
_LINK = "POST /api/v1/auth/oauth/google/link"

# The query parameters in which the callback answers. A caller's own of these names are dropped.
_ANSWER_PARAMETERS = frozenset({"code", "error", "link_code"})

# The flow of a code: /exchange turns only the first into tokens, and /link takes only the second.
_LOGIN_FLOW = "login"
_LINK_FLOW = "link"

_GOOGLE = "google"  # ``oauth_accounts.provider``
_SECOND_LOOK_SECONDS = 0.5  # for a change whose store call failed: the person waits for the error

_DEV_REDIRECT_URI = "http://localhost:8001/api/v1/auth/oauth/google/callback"
_DEV_REDIRECT_ORIGINS = "http://localhost:3000"

oauth_router = APIRouter()


# --------------------------------------------------------------------------- #
# State + PKCE store seam                                                      #
# --------------------------------------------------------------------------- #
# What /start knows must survive to /callback. It is deliberately behind a tiny
# async seam so a single process uses the in-memory default while a
# multi-instance deployment injects a Redis-backed implementation (the browser
# can hit any instance on callback).


@dataclass(frozen=True)
class PendingAuthorization:
    """What /start remembers under ``state`` until the callback.

    ``binding_hash`` is the sha256 of the browser's cookie, so reading the store is not enough to
    finish somebody's sign-in.
    """

    code_verifier: str
    redirect_uri: str
    nonce: str
    binding_hash: str


class InMemoryOAuthStateStore:
    """Process-local pending-authorization store with per-entry TTL.

    Suitable for single-instance / dev / tests only — entries are lost on
    restart and not shared across workers. Use ``RedisOAuthStateStore`` when
    more than one instance may serve the callback.
    """

    def __init__(self, *, clock: Callable[[], float] = time.monotonic) -> None:
        self._clock = clock
        # state -> (pending, expires_at_monotonic)
        self._entries: dict[str, tuple[PendingAuthorization, float]] = {}

    async def put(
        self, state: str, pending: PendingAuthorization, *, ttl_seconds: int = OAUTH_STATE_TTL_SECONDS,
    ) -> None:
        self._entries[state] = (pending, self._clock() + ttl_seconds)

    async def pop(self, state: str) -> PendingAuthorization | None:
        """Single-use: remove and return the entry, or ``None`` if missing/expired."""
        entry = self._entries.pop(state, None)
        if entry is None:
            return None
        pending, expires_at = entry
        if self._clock() >= expires_at:
            return None
        return pending

    def __len__(self) -> int:  # test/introspection convenience
        return len(self._entries)


class RedisOAuthStateStore:
    """Redis-backed pending-authorization store (multi-instance safe).

    TTL is enforced by Redis key expiry; ``pop`` is one GETDEL, so of two callbacks
    with the same state only one gets the entry.
    """

    _PREFIX = "oauth:google:state:"

    def __init__(self, redis_client: Any) -> None:
        self._redis = redis_client

    async def put(
        self, state: str, pending: PendingAuthorization, *, ttl_seconds: int = OAUTH_STATE_TTL_SECONDS,
    ) -> None:
        await self._redis.set(self._PREFIX + state, json.dumps(asdict(pending)), ex=ttl_seconds)

    async def pop(self, state: str) -> PendingAuthorization | None:
        stored = await self._redis.getdel(self._PREFIX + state)
        if stored is None:
            return None
        try:
            return PendingAuthorization(**json.loads(stored))
        except (TypeError, ValueError):  # written by a version with another format: start again
            logger.warning("oauth_state_unreadable")
            return None


# --------------------------------------------------------------------------- #
# One-time codes                                                               #
# --------------------------------------------------------------------------- #
# The callback hands the browser a code in the URL, and the app exchanges it by
# POST. The stores keep only the code's hash: a dump of them gives no usable code.
# The payload names its ``flow``; whoever takes a code must check it.


def _code_hash(code: str) -> str:
    # surrogatepass: JSON can hold a lone surrogate, and a code that nobody issued is unknown, not an error.
    return hashlib.sha256(code.encode("utf-8", "surrogatepass")).hexdigest()


class InMemoryOneTimeCodeStore:
    """One process only: development and tests."""

    def __init__(self, clock: Callable[[], float] = time.monotonic) -> None:
        self._clock = clock
        # sha256 of the code -> (payload, expires_at_monotonic)
        self._entries: dict[str, tuple[dict[str, Any], float]] = {}

    async def put(self, code: str, payload: dict[str, Any], *, ttl_seconds: int = OAUTH_CODE_TTL_SECONDS) -> None:
        now = self._clock()
        self._entries = {key: entry for key, entry in self._entries.items() if entry[1] > now}
        self._entries[_code_hash(code)] = (payload, now + ttl_seconds)

    async def take(self, code: str) -> dict[str, Any] | None:
        """Single-use: remove and return the payload, or ``None`` if unknown, used or expired."""
        payload, expires_at = self._entries.pop(_code_hash(code), (None, 0.0))
        return payload if self._clock() < expires_at else None


class RedisOneTimeCodeStore:
    """All instances. ``take`` is one GETDEL, so a code sent twice at once is still used once."""

    _PREFIX = "oauth:google:code:"

    def __init__(self, redis: Any) -> None:
        self._redis = redis

    async def put(self, code: str, payload: dict[str, Any], *, ttl_seconds: int = OAUTH_CODE_TTL_SECONDS) -> None:
        await self._redis.set(self._PREFIX + _code_hash(code), json.dumps(payload), ex=ttl_seconds)

    async def take(self, code: str) -> dict[str, Any] | None:
        stored = await self._redis.getdel(self._PREFIX + _code_hash(code))
        return None if stored is None else json.loads(stored)


# --------------------------------------------------------------------------- #
# Where the browser may be sent                                                #
# --------------------------------------------------------------------------- #


class OAuthConfigError(RuntimeError):
    """The Google sign-in settings are unsafe or incomplete. The text names variables, never their values."""


# Python and a browser read a URL with one of these differently, so the check would not be about the browser's target.
_UNSAFE_IN_URL = re.compile(r"[\x00-\x20\x7f\\*#]")
_DEFAULT_PORTS = {"http": 80, "https": 443}


def _origin(url: str) -> tuple[str, str] | None:
    """The (scheme, host[:port]) of an absolute http(s) URL in lower case without a default port; else None."""
    if _UNSAFE_IN_URL.search(url):
        return None
    try:
        parts = urlsplit(url)
        host, port = parts.hostname, parts.port
    except ValueError:
        return None
    if parts.scheme not in _DEFAULT_PORTS or not host or "@" in parts.netloc:
        return None
    if ":" in host:
        host = f"[{host}]"  # IPv6
    if port is None or port == _DEFAULT_PORTS[parts.scheme]:
        return parts.scheme, host
    return parts.scheme, f"{host}:{port}"


def parse_allowed_origins(raw: str) -> frozenset[tuple[str, str]]:
    """The comma-separated origins of ``OAUTH_ALLOWED_REDIRECT_ORIGINS`` as (scheme, host[:port]).

    Raises:
        OAuthConfigError: an entry is not a plain http(s) origin. A path is refused, because it would not be checked.
    """
    origins = set()
    for entry in filter(None, (part.strip() for part in raw.split(","))):
        origin = _origin(entry)
        if origin is None or "?" in entry or urlsplit(entry).path not in ("", "/"):
            raise OAuthConfigError("OAUTH_ALLOWED_REDIRECT_ORIGINS must list only http(s) origins (scheme://host[:port])")
        origins.add(origin)
    return frozenset(origins)


def redirect_allowed(uri: str, allowed: frozenset[tuple[str, str]]) -> bool:
    """Whether the browser may be sent to ``uri`` with a code: its origin is listed. The path is the app's own."""
    return _origin(uri) in allowed


def _answer_url(redirect_uri: str, **answer: str) -> str:
    """``redirect_uri`` with the answer added. The caller's own query stays, except for the names of an answer."""
    parts = urlsplit(redirect_uri)
    query = [(k, v) for k, v in parse_qsl(parts.query, keep_blank_values=True) if k not in _ANSWER_PARAMETERS]
    return urlunsplit(parts._replace(query=urlencode([*query, *answer.items()])))


# --------------------------------------------------------------------------- #
# Config gate + wiring helpers                                                 #
# --------------------------------------------------------------------------- #


def google_oauth_settings_from_env(*, strict: bool | None = None) -> GoogleOAuthSettings | None:
    """Build ``GoogleOAuthSettings`` from the environment, or ``None`` if disabled.

    The feature is OFF unless BOTH ``GOOGLE_OAUTH_CLIENT_ID`` and
    ``GOOGLE_OAUTH_CLIENT_SECRET`` are present. ``GOOGLE_OAUTH_REDIRECT_URI`` and
    ``OAUTH_ALLOWED_REDIRECT_ORIGINS`` have a localhost default in development and test
    only. The endpoints and the issuer are Google's unless
    ``GOOGLE_OAUTH_AUTHORIZE_URL``, ``_TOKEN_URL``, ``_JWKS_URL`` or ``_ISSUER``
    names another; a blank value means Google's.

    Args:
        strict: whether the environment is strict; read from the environment when None.

    Raises:
        OAuthConfigError: in strict, when one of the two redirect settings is missing or blank.
    """
    client_id = os.getenv("GOOGLE_OAUTH_CLIENT_ID", "").strip()
    client_secret = os.getenv("GOOGLE_OAUTH_CLIENT_SECRET", "").strip()
    if not client_id or not client_secret:
        return None
    redirect_uri = os.getenv("GOOGLE_OAUTH_REDIRECT_URI", "").strip()
    if in_strict_environment() if strict is None else strict:
        missing = [] if redirect_uri else ["GOOGLE_OAUTH_REDIRECT_URI"]
        if not parse_allowed_origins(os.getenv("OAUTH_ALLOWED_REDIRECT_ORIGINS", "")):
            missing.append("OAUTH_ALLOWED_REDIRECT_ORIGINS")
        if missing:
            raise OAuthConfigError(f"Google sign-in is on, so staging and production need {' and '.join(missing)}")
    scope = os.getenv("GOOGLE_OAUTH_SCOPE", "openid email profile").strip()
    return GoogleOAuthSettings(
        client_id=client_id,
        client_secret=client_secret,
        redirect_uri=redirect_uri or _DEV_REDIRECT_URI,
        scope=scope,
        authorize_url=os.getenv("GOOGLE_OAUTH_AUTHORIZE_URL", "").strip() or GOOGLE_AUTH_URL,
        token_url=os.getenv("GOOGLE_OAUTH_TOKEN_URL", "").strip() or GOOGLE_TOKEN_URL,
        jwks_url=os.getenv("GOOGLE_OAUTH_JWKS_URL", "").strip() or GOOGLE_JWKS_URL,
        issuer=os.getenv("GOOGLE_OAUTH_ISSUER", "").strip() or GOOGLE_ISSUER,
    )


def allowed_redirect_origins_from_env() -> frozenset[tuple[str, str]]:
    """The allow-list. Call it after ``google_oauth_settings_from_env``, which refuses a missing one in strict."""
    return parse_allowed_origins(os.getenv("OAUTH_ALLOWED_REDIRECT_ORIGINS", "").strip() or _DEV_REDIRECT_ORIGINS)


def default_httpx_client_factory() -> Any:
    """Create a real ``httpx.AsyncClient`` for the production token exchange and the JWKS fetch."""
    import httpx

    return httpx.AsyncClient(timeout=10.0)


def _require_oauth_settings(request: Request) -> GoogleOAuthSettings:
    """Resolve OAuth settings from app state; 404 when the feature is disabled."""
    settings = getattr(request.app.state.service, "oauth_settings", None)
    if settings is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Google OAuth is not configured",
        )
    return settings


def _backend_unavailable() -> HTTPException:
    return HTTPException(
        status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
        detail={"code": "IDENTITY_BACKEND_UNAVAILABLE", "message": "Sign-in service is unavailable, try again later"},
    )


def _store(svc: Any, name: str) -> Any:
    """The wired store, or 503: a store made here would not be shared with the other instances."""
    store = getattr(svc, name, None)
    if store is None:
        logger.error("google_oauth_store_missing", store=name)
        raise _backend_unavailable()
    return store


def _id_token_verifier(svc: Any) -> Callable[..., Any]:
    """The wired verifier, or the default one on the state's key cache; 503 when there is neither."""
    verifier = getattr(svc, "oauth_id_token_verifier", None)
    if verifier is not None:
        return verifier
    jwks = getattr(svc, "oauth_jwks_cache", None)
    if jwks is None:
        logger.error("google_oauth_key_cache_missing")
        raise _backend_unavailable()
    return functools.partial(verify_id_token_async, jwks=jwks)


class OAuthExchangeRequest(BaseModel):
    """The one-time code of a Google sign-in."""

    code: str = Field(..., description="The code from the redirect_uri's query")


class OAuthLinkRequest(BaseModel):
    """The code of a Google sign-in that met an account with a password, and that password.

    The lengths also refuse a lone surrogate, which the password hasher cannot take, before the code is used up.
    """

    link_code: str = Field(..., description="The link_code from the redirect_uri's query")
    password: str = Field(..., min_length=1, max_length=1024, description="The account's password")


# --------------------------------------------------------------------------- #
# Endpoints                                                                    #
# --------------------------------------------------------------------------- #


@oauth_router.get(
    "/auth/oauth/google/start",
    status_code=status.HTTP_302_FOUND,
    response_class=RedirectResponse,
    tags=["OAuth"],
)
async def google_oauth_start(request: Request, redirect_uri: str = "") -> RedirectResponse:
    """Begin Google sign-in: persist state + PKCE + nonce, bind them to this browser, redirect to the consent screen."""
    settings = _require_oauth_settings(request)
    svc = request.app.state.service
    if not redirect_allowed(redirect_uri, getattr(svc, "oauth_allowed_origins", None) or frozenset()):
        logger.warning("google_oauth_redirect_refused")
        await audit_login_refused("oauth_redirect_refused", action=_START, user_id=None)
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail={"code": "REDIRECT_URI_NOT_ALLOWED", "message": "This redirect_uri is not allowed"},
        )
    store = _store(svc, "oauth_state_store")

    nonce, binding = secrets.token_urlsafe(24), secrets.token_urlsafe(32)
    auth_req = build_authorization_url(settings, nonce=nonce)
    pending = PendingAuthorization(
        code_verifier=auth_req.code_verifier,
        redirect_uri=redirect_uri,
        nonce=nonce,
        binding_hash=hashlib.sha256(binding.encode()).hexdigest(),
    )
    with identity_backend_or_503("google_start"), identity_backend("oauth_state_put"):
        await store.put(auth_req.state, pending, ttl_seconds=OAUTH_STATE_TTL_SECONDS)

    logger.info("google_oauth_start")
    response = _redirect(auth_req.url)
    response.set_cookie(
        OAUTH_STATE_COOKIE, binding, max_age=OAUTH_STATE_TTL_SECONDS, path=_COOKIE_PATH,
        secure=_cookie_is_secure(settings), httponly=True, samesite="lax",
    )
    return response


@oauth_router.get(
    "/auth/oauth/google/callback",
    status_code=status.HTTP_302_FOUND,
    response_class=RedirectResponse,
    tags=["OAuth"],
)
async def google_oauth_callback(
    request: Request, state: str = "", code: str = "", error: str = "",
) -> RedirectResponse:
    """Complete Google sign-in: validate state + cookie, exchange code, verify id_token, find or create the account.

    Sends the browser back to the app with a one-time code for ``/exchange``, or with an ``error``. Until the state and
    the cookie match there is no redirect: the request may be somebody else's (login CSRF).
    """
    settings = _require_oauth_settings(request)
    svc = request.app.state.service
    state_store = _store(svc, "oauth_state_store")
    code_store = _store(svc, "oauth_code_store")
    _store(svc, "oauth_account_repository")
    verifier = _id_token_verifier(svc)

    # Consume the state first: a callback in the wrong browser uses it up as well.
    with identity_backend_or_503("google_callback"), identity_backend("oauth_state_pop"):
        pending = await state_store.pop(state)
    binding = request.cookies.get(OAUTH_STATE_COOKIE, "")
    if pending is None or not hmac.compare_digest(
        hashlib.sha256(binding.encode()).hexdigest(), pending.binding_hash
    ):
        # The cookie stays: it can belong to a sign-in that this browser really started.
        logger.warning("google_oauth_state_mismatch", known_state=pending is not None, has_cookie=bool(binding))
        await audit_login_refused("oauth_state_mismatch", action=_CALLBACK, user_id=None)
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail={"code": "OAUTH_STATE_MISMATCH", "message": "This sign-in was not started here or has expired. Start again."},
        )

    if error or not code:
        # The user pressed Cancel, or Google refused. Its text is the caller's to choose, so it is not logged.
        logger.info("google_oauth_not_granted")
        answer = {"error": "oauth_failed"}
    else:
        user_id = None
        try:
            answer, user_id = await _finish_callback(svc, settings, verifier, code_store, code=code, pending=pending)
        except HTTPException as exc:
            blocked = exc.status_code == status.HTTP_403_FORBIDDEN
            user_id = getattr(exc, "user_id", None)
            logger.warning("google_oauth_callback_refused", status=exc.status_code)
            answer = {"error": "account_unavailable" if blocked else "oauth_failed"}
        except Exception as exc:  # the browser is in the middle of a sign-in: a JSON 500 would strand it
            logger.error("google_oauth_callback_failed", error_type=type(exc).__name__)
            answer = {"error": "oauth_failed"}
        if "error" in answer:  # no /exchange will follow, so the row of this sign-in is written here
            await audit_login_refused(answer["error"], action=_CALLBACK, user_id=user_id)

    response = _redirect(_answer_url(pending.redirect_uri, **answer))
    response.delete_cookie(
        OAUTH_STATE_COOKIE, path=_COOKIE_PATH, secure=_cookie_is_secure(settings), httponly=True, samesite="lax",
    )
    return response


async def _finish_callback(
    svc: Any, settings: GoogleOAuthSettings, verifier: Callable[..., Any], code_store: Any, *, code: str,
    pending: PendingAuthorization,
) -> tuple[dict[str, str], UUID | None]:
    """Google's ``code`` turned into one of ours: the answer for the app's URL, and the account when it is known.

    No session exists yet.
    """
    # 1. Exchange the authorization code for tokens (injectable HTTP client).
    client_factory = getattr(svc, "oauth_http_client_factory", None) or default_httpx_client_factory
    http_client = client_factory()
    try:
        tokens = await exchange_code_for_tokens(
            settings, code=code, code_verifier=pending.code_verifier, http_client=http_client,
        )
        id_token = tokens.get("id_token")
    except Exception as exc:
        logger.warning("google_oauth_token_exchange_failed", error_type=type(exc).__name__)
        return {"error": "oauth_failed"}, None
    finally:
        aclose = getattr(http_client, "aclose", None)
        if aclose is not None:
            try:
                await aclose()
            except Exception:  # noqa: BLE001 - closing a client must not mask the flow
                pass
    if not id_token:
        logger.warning("google_oauth_id_token_missing")
        return {"error": "oauth_failed"}, None

    # 2. VERIFY the id_token via the existing verifier (injectable for tests). The nonce binds it to this sign-in.
    try:
        verified = verifier(id_token, settings, expected_nonce=pending.nonce)
        identity: GoogleIdentity = await verified if inspect.isawaitable(verified) else verified
    except EmailNotVerified:
        logger.warning("google_oauth_email_not_verified")
        return {"error": "email_not_verified"}, None
    except Exception as exc:
        logger.warning("google_oauth_id_token_invalid", error_type=type(exc).__name__)
        return {"error": "oauth_failed"}, None

    # 3. Find the account of the Google subject, or create one.
    resolution = await resolve_google_user(svc, identity)
    if resolution.kind == "unverified":
        logger.warning("google_oauth_email_not_verified")
        return {"error": "email_not_verified"}, None
    if resolution.kind == "link_required":
        # Nothing is said about the state of an account that this person has not proven to be theirs.
        link_code = secrets.token_urlsafe(32)
        await code_store.put(
            link_code,
            {"user_id": str(resolution.user_id), "subject": identity.provider_user_id, "flow": _LINK_FLOW,
             "pwm": resolution.password_mark},
            ttl_seconds=OAUTH_LINK_CODE_TTL_SECONDS,
        )
        logger.info("google_oauth_link_required", user_id=str(resolution.user_id))
        return {"error": "account_link_required", "link_code": link_code}, resolution.user_id
    user = resolution.user
    if user is None:  # linked, but the account has ended: never a second account for the same subject
        logger.warning("google_oauth_login_blocked", user_id=str(resolution.user_id), reason="Account not found")
        return {"error": "account_unavailable"}, resolution.user_id

    # 4. An account that may not sign in gets no code. /exchange asks again.
    if not _sign_in_allowed(user, user.user_id):
        return {"error": "account_unavailable"}, user.user_id

    # 5. Hand the browser a one-time code. The flow keeps it apart from other codes in the same store.
    one_time_code = secrets.token_urlsafe(32)
    await code_store.put(
        one_time_code,
        {"user_id": str(user.user_id), "subject": identity.provider_user_id, "amr": ["google"], "flow": _LOGIN_FLOW},
        ttl_seconds=OAUTH_CODE_TTL_SECONDS,
    )
    logger.info("google_oauth_callback_succeeded", user_id=str(user.user_id))
    return {"code": one_time_code}, user.user_id


@oauth_router.post(
    "/auth/oauth/google/exchange",
    response_model=SignInResponse,
    dependencies=[Depends(no_store)],
    tags=["OAuth"],
)
async def google_oauth_exchange(request_data: OAuthExchangeRequest, request: Request) -> SignInResponse:
    """Exchange the one-time code of the callback for the standard token pair, identical to password login, or for the
    same step to a second factor (MVP-344).

    The code works once, whatever the answer. The account is read again: it can have ended since the callback.
    """
    _require_oauth_settings(request)
    svc = request.app.state.service
    code_store = _store(svc, "oauth_code_store")

    payload = await _take_code(code_store, request_data.code, flow=_LOGIN_FLOW, operation="google_exchange", action=_EXCHANGE)
    user_id = UUID(payload["user_id"])

    async with audited_sign_in(user_id, action=_EXCHANGE) as progress:
        # Enforce the SAME account-status gate as password login: a SUSPENDED /
        # INACTIVE / locked account MUST NOT obtain tokens via the Google flow (authz
        # bypass caught in Wave-5 adversarial verify). A Google-verified email already
        # satisfies email-verification, so a residual "Email verification required" does
        # not block here; suspension and lockout DO.
        with identity_backend_or_503("google_exchange", user_id=user_id), identity_backend("account_read"):
            user = await svc.user_repository.get_by_id(user_id)
        if not _sign_in_allowed(user, user_id):
            await audit_login_refused("account_unavailable", action=_EXCHANGE, user_id=user_id)
            raise _account_unavailable()
        amr, subject = tuple(payload["amr"]), payload.get("subject", "")  # a code of the last release names none
        answer = await _sign_in(
            svc, request, user, amr=amr, operation="google_exchange", refused=_account_unavailable,
            action=_EXCHANGE, progress=progress, google_subject=subject,
        )
        if not isinstance(answer, TokenResponse):
            # After the factor was looked up: a reset deletes both at once, so a link that is still there says that the
            # factor was looked up before it (WS-08.F4).
            with identity_backend_or_503("google_exchange", user_id=user_id), identity_backend("account_link_read"):
                linked = await _still_linked(svc, user_id, subject)
            progress.row_begun = True
            if not linked:
                await audit_login_refused("account_unavailable", action=_EXCHANGE, user_id=user_id)
                raise _account_unavailable()
            await audit_step(answer, AuditEventType.AUTH_OAUTH_LOGIN, action=_EXCHANGE, user_id=user_id, amr=amr)
        return answer


@oauth_router.post(
    "/auth/oauth/google/link",
    response_model=SignInResponse,
    dependencies=[Depends(no_store)],
    tags=["OAuth"],
)
async def google_oauth_link(request_data: OAuthLinkRequest, request: Request) -> SignInResponse:
    """Link the Google identity of a callback to the account with its address, once the password proves the account.

    Google proved the address and the password proves the account, so a pending account becomes active. The code works
    once, whatever the answer. As at login, a blocked account and a wrong password have the same answer, and a wrong
    password counts towards the lock. A code from before the password was set links nothing: whoever began that sign-in need
    not be the one who set the password (WS-08.F5). Only who knows the password is told so.

    The password proves the account for the link; a second factor is asked for after it, and the link stays (MVP-344).
    """
    # Imported here: api_auth imports this module.
    from .api_auth import _constant_time_dummy_verify, _hash_of_password_now, _invalid_credentials

    _require_oauth_settings(request)
    svc = request.app.state.service
    code_store = _store(svc, "oauth_code_store")
    accounts = _store(svc, "oauth_account_repository")

    payload = await _take_code(code_store, request_data.link_code, flow=_LINK_FLOW, operation="google_link", action=_LINK)
    user_id = UUID(payload["user_id"])
    with identity_backend_or_503("google_link", user_id=user_id), identity_backend("account_read"):
        user = await svc.user_repository.get_by_id(user_id)
    if not _sign_in_allowed(user, user_id):
        await _constant_time_dummy_verify(svc.password_service, request_data.password)
        await audit_login_refused("account_unavailable", action=_LINK, user_id=user_id)
        raise _invalid_credentials()

    result = await svc.password_service.verify_password_async(request_data.password, user.password_hash)
    if not result.is_valid:
        await svc.user_service.record_login_attempt(user_id, success=False)
        await audit_wrong_password(
            svc.user_repository, getattr(svc, "step_up_guard", None), user_id, action=_LINK)
        raise _invalid_credentials()
    if payload.get("pwm") != password_mark(user.password_hash):
        logger.warning("google_oauth_code_refused", known_code=True)
        await audit_login_refused("oauth_code_refused", action=_LINK, user_id=user_id)
        raise _invalid_code()

    async with _audited_link(user_id) as progress:
        # The password may have changed while the verify waited for its thread.
        password_hash = await _hash_of_password_now(
            svc.user_repository, svc.password_service, user_id, request_data.password, user.password_hash,
        )
        if password_hash is None:
            await audit_login_refused("bad_password", action=_LINK, user_id=user_id)
            raise _invalid_credentials()
        if not await svc.user_service.record_login_attempt(user_id, success=True):
            await audit_login_refused("account_unavailable", action=_LINK, user_id=user_id)
            raise _invalid_credentials()

        refused, reason, linked = None, "", False
        try:
            with identity_backend_or_503("google_link", user_id=user_id), identity_backend("account_link"):
                try:
                    progress.unanswered = "oauth_accounts"
                    await accounts.link(user_id, _GOOGLE, payload["subject"], password_hash=password_hash)
                    linked, progress.unanswered = True, None
                    if _is_unverified(user):
                        # If this fails, the next Google sign-in repairs it: the subject is linked now.
                        progress.unanswered = "users"
                        await _verify_address(svc, user_id, action=_LINK, second_look=True)
                        progress.unanswered = None
                        await _audit_account(AuditOutcome.SUCCESS, "email_verified", action=_LINK, user_id=user_id)
                except OAuthSubjectAlreadyLinked:
                    reason = "oauth_subject_linked"
                    refused = HTTPException(
                        status_code=status.HTTP_409_CONFLICT,
                        detail={"code": "OAUTH_SUBJECT_LINKED",
                                "message": "This Google account is linked to another account"},
                    )
                except EntityNotFoundError:  # deleted, or its password changed, since the check above
                    refused, reason = _invalid_credentials(), "account_unavailable"
            if refused is not None:
                logger.warning("google_oauth_link_refused", user_id=str(user_id), status=refused.status_code)
                await audit_login_refused(reason, action=_LINK, user_id=user_id)
                raise refused
            logger.info("google_oauth_account_linked", user_id=str(user_id))
            answer = await _sign_in(
                svc, request, user, amr=(_GOOGLE,), operation="google_link", refused=_invalid_credentials,
                action=_LINK, progress=progress, password_hash=password_hash, reason_code="account_linked",
            )
        except BaseException as exc:
            # The link is for good, although no session began. One that the store neither confirmed nor refused may be: the
            # call failed, or it was cancelled (WS-13.F6).
            async def write_row(outcome: AuditOutcome) -> None:
                await bounded(audit_auth_event(AuditEventType.AUTH_OAUTH_LOGIN, outcome=outcome, action=_LINK,
                                               user_id=user_id, reason_code="account_linked"))

            async def is_linked() -> bool:
                return await accounts.get_user_id(_GOOGLE, payload["subject"]) == user_id

            if linked and not getattr(request.state, "sign_in_row_begun", False):
                await write_row(AuditOutcome.PARTIAL)
            elif not linked and refused is None:
                await _audit_unless_absent(exc, is_linked, functools.partial(write_row, AuditOutcome.ERROR))
            raise
        if not isinstance(answer, TokenResponse):
            await _audit_link_without_session(user_id)
        return answer


async def _audit_link_without_session(user_id: UUID) -> None:
    """Write the row of a link that is stored for good, although no session began."""
    await audit_auth_event(AuditEventType.AUTH_OAUTH_LOGIN, outcome=AuditOutcome.PARTIAL, action=_LINK,
                           user_id=user_id, reason_code="account_linked")


@dataclass
class _LinkProgress(SignInProgress):
    """``unanswered`` is the store of a change that was sent and not confirmed."""

    unanswered: str | None = None


@contextlib.asynccontextmanager
async def _audited_link(user_id: UUID) -> AsyncIterator[_LinkProgress]:
    """``audited_sign_in`` for the link route: its row also names the store of a change that may still be made (WS-13.F6)."""
    progress = _LinkProgress()
    try:
        yield progress
    except Exception as exc:
        if getattr(exc, "status_code", 500) >= 500:
            await audit_auth_event(
                AuditEventType.AUTH_LOGIN_FAILED, outcome=AuditOutcome.ERROR, action=_LINK, user_id=user_id,
                reason_code="session_unavailable", session_id=progress.session_id,
                extra=None if progress.unanswered is None else {"stores": progress.unanswered})
        raise


async def _take_code(code_store: Any, code: str, *, flow: str, operation: str, action: str) -> dict[str, Any]:
    """The payload of a one-time code of this ``flow``; 400 for every other code, which is then used up too."""
    with identity_backend_or_503(operation), identity_backend("oauth_code_take"):
        payload = await code_store.take(code)
    if payload is None or payload.get("flow") != flow:
        logger.warning("google_oauth_code_refused", known_code=payload is not None)
        await audit_login_refused("oauth_code_refused", action=action, user_id=None)
        raise _invalid_code()
    return payload


def _invalid_code() -> HTTPException:
    return HTTPException(
        status_code=status.HTTP_400_BAD_REQUEST,
        detail={"code": "INVALID_CODE", "message": "This code is invalid, used or expired. Sign in again."},
    )


async def _still_linked(svc: Any, user_id: UUID, subject: str) -> bool:
    """Whether this Google account still signs in to the account: a reset of the credentials removes every link.

    Another link does not count. The owner may link their own Google account while a code of somebody else still lives.
    """
    return await svc.oauth_account_repository.get_user_id(_GOOGLE, subject) == user_id


async def _sign_in(
    svc: Any, request: Request, user: Any, *, amr: tuple[str, ...], operation: str,
    refused: Callable[[], HTTPException], action: str, progress: SignInProgress, password_hash: str | None = None,
    reason_code: str | None = None, mfa: bool = False, google_subject: str | None = None,
) -> SignInResponse:
    """Start a session and issue the normal Solace tokens (mirror the password-login path).

    ``password_hash`` is given when a password was proven: a change of it since then refuses the sign-in as well.
    ``mfa`` says that a second factor was proven just now, also after a password. Without it the answer is the step to one
    when the account needs it (MVP-344); nothing is started or counted then, and the caller writes the row.
    ``google_subject`` is given when nothing but this Google account was proven: there is no session unless it is still
    linked (WS-08.F4).
    """
    user_id = user.user_id
    proven = user if password_hash is None else user.model_copy(update={"password_hash": password_hash})
    if not mfa and (step := await step_up(svc, proven, amr=amr, operation=operation)) is not None:
        return step
    with identity_backend_or_503(operation, user_id=user_id):
        progress.session_begun = True
        session = await open_session(
            svc.session_manager, user,
            action=action,
            ip_address=request_ip(request),
            user_agent=request.headers.get("user-agent"),
        )
    progress.session_id = session.session_id

    # As in password login: a deletion or a suspension that was stored before this session existed is seen here, and a
    # deletion that is stored after this read ends this session too.
    changed = False
    try:
        with identity_backend_or_503(operation, user_id=user_id), identity_backend("account_recheck"):
            current = await svc.user_repository.get_by_id(user_id)
            unlinked = google_subject is not None and not await _still_linked(svc, user_id, google_subject)
        changed = unlinked or not _sign_in_allowed(current, user_id) or password_hash not in (None, current.password_hash)
        if changed:
            raise refused()
    except HTTPException:
        try:
            await svc.session_manager.revoke_session(session.session_id)  # no token names it yet
        except Exception as exc:
            logger.error("login_session_revoke_failed", user_id=str(user_id), error_type=type(exc).__name__)
        if changed:
            progress.row_begun = True
            await audit_login_refused("account_unavailable", action=action, user_id=user_id)
        raise
    if not mfa and (step := await step_up_since(
            svc, proven, session.session_id, amr=amr, operation=operation)) is not None:
        return step

    token_pair = await issue_token_pair(
        svc.jwt_service, svc.user_service, user,
        session_id=session.session_id,
        amr=amr,
        mfa=mfa,
        not_after=svc.session_manager.ends_at(session),
    )
    try:
        svc.increment_stat("logins")
    except Exception:  # stat counter is best-effort
        pass

    by_google = _GOOGLE in amr
    logger.info("google_oauth_login_succeeded" if by_google else "user_logged_in", user_id=str(user.user_id))
    request.state.sign_in_row_begun = progress.row_begun = True
    await audit_auth_event(AuditEventType.AUTH_OAUTH_LOGIN if by_google else AuditEventType.AUTH_LOGIN_SUCCEEDED,
                           outcome=AuditOutcome.SUCCESS, action=action, user_id=user_id,
                           reason_code=reason_code, session_id=session.session_id, amr=amr, mfa=mfa)
    return TokenResponse(
        access_token=token_pair.access_token,
        refresh_token=token_pair.refresh_token,
        token_type=token_pair.token_type,
        expires_in=token_pair.expires_in,
    )


def _redirect(url: str) -> RedirectResponse:
    """A 302 whose URL holds a state or a code, so no cache may keep it."""
    return RedirectResponse(url=url, status_code=status.HTTP_302_FOUND, headers={"Cache-Control": "no-store"})


def _cookie_is_secure(settings: GoogleOAuthSettings) -> bool:
    """A browser never sends a Secure cookie to a plain http callback (development, the E2E stack)."""
    return urlsplit(settings.redirect_uri).scheme == "https"


def _account_unavailable() -> HTTPException:
    return HTTPException(
        status_code=status.HTTP_401_UNAUTHORIZED,
        detail={"code": "ACCOUNT_UNAVAILABLE", "message": "This account cannot be used at the moment"},
    )


class _AccountEnded(HTTPException):
    """The account was deleted during the callback. It carries the id for the audit row."""

    def __init__(self, user_id: UUID) -> None:
        super().__init__(status_code=status.HTTP_403_FORBIDDEN, detail="Account is not permitted to sign in")
        self.user_id = user_id


def _account_deleted(user_id: UUID) -> HTTPException:
    logger.warning("google_oauth_login_blocked", user_id=str(user_id), reason="Account has been deleted")
    return _AccountEnded(user_id)


def _sign_in_allowed(user: Any | None, user_id: UUID) -> bool:
    """False for an account that is gone, suspended, inactive or locked."""
    can_login, login_error = user.can_login() if user is not None else (False, "Account not found")
    if can_login or login_error == "Email verification required":
        return True
    logger.warning("google_oauth_login_blocked", user_id=str(user_id), reason=login_error)
    return False


@dataclass(frozen=True)
class GoogleResolution:
    """Which account a Google identity signs in to.

    ``user``: this one; ``user`` is None when the subject is linked to an account that has ended. ``link_required``: the
    account ``user_id`` has the same address, and only its password can link the subject to it; ``password_mark`` says which
    password it has now. ``unverified``: Google did not verify the address.
    """

    kind: Literal["user", "link_required", "unverified"]
    user: Any | None = None
    user_id: UUID | None = None
    password_mark: str | None = None


async def resolve_google_user(svc: Any, identity: GoogleIdentity) -> GoogleResolution:
    """Find the account of the Google subject, or create one when neither the subject nor the address is known.

    The subject alone decides (MVP-102). Whoever registered an address first need not be its owner, so an account that
    only has the same address is neither changed nor returned as the user.
    """
    if not identity.email_verified:
        return GoogleResolution("unverified")
    address = _google_address(identity)
    linked = await _linked_account(svc, identity, address)
    if linked is not None:
        return linked
    existing = await svc.user_repository.get_by_email(address)
    if existing is None:
        user = await _create_google_user(svc, identity, address)
        if user is not None:
            return GoogleResolution("user", user, user.user_id)
        # Perhaps another sign-in of the same person was first, or the address was taken since the read above. Or the
        # account was stored after all: a lost reply can follow the commit, and its link then leads to it.
        linked = await _linked_account(svc, identity, address)
        if linked is not None:
            return linked
        existing = await svc.user_repository.get_by_email(address)
        if existing is None:
            raise _account_not_created()
    return GoogleResolution(
        "link_required", user_id=existing.user_id, password_mark=password_mark(existing.password_hash))


async def _audit_account(outcome: AuditOutcome, reason_code: str, *, action: str, user_id: UUID | None) -> None:
    """The row of an account that Google made or of an address that it confirmed, with the codes of a registration and of
    verify-email (WS-13.F6). Waits for it a second at most: the browser is in the middle of a sign-in."""
    await bounded(audit_auth_event(
        AuditEventType.SECURITY_EVENT, outcome=outcome, action=action, user_id=user_id, reason_code=reason_code))


def _google_address(identity: GoogleIdentity) -> str:
    """The spelling under which registration stores the address, so that an account with it is found."""
    try:
        return normalize_email(identity.email.strip())
    except ValueError:  # a provisioned account can have an address that registration refuses
        return identity.email.lower().strip()


def _is_unverified(user: Any) -> bool:
    """Whether the address or the account still waits for verification: strict refuses the password of either."""
    return not user.email_verified or user.status == AccountStatus.PENDING_VERIFICATION


async def _linked_account(svc: Any, identity: GoogleIdentity, address: str) -> GoogleResolution | None:
    """The account that the subject is linked to, or None. Its state is not checked here; an ended one has no user."""
    user_id = await svc.oauth_account_repository.get_user_id(_GOOGLE, identity.provider_user_id)
    if user_id is None:
        return None
    user = await svc.user_repository.get_by_id(user_id)
    if user is not None and _is_unverified(user) and user.email == address:
        # The last step of the sign-in that linked it failed.
        user = await _mark_email_verified(svc, user)
        await _audit_account(AuditOutcome.SUCCESS, "email_verified", action=_CALLBACK, user_id=user_id)
    return GoogleResolution("user", user, user_id)


def _google_display_name(identity: GoogleIdentity, address: str) -> str:
    """The name of a new account: the one of the Google profile, or else the local part of the address (WS-14.F5).

    The person cannot correct it here, so a name that is too long is cut and one that is refused is replaced.
    """
    for text in (identity.name or "", address.split("@", 1)[0]):
        with contextlib.suppress(ValueError):
            return clean_display_name(text.strip()[:DISPLAY_NAME_MAX_LENGTH])
    return "Solace user"


async def _create_google_user(svc: Any, identity: GoogleIdentity, address: str) -> Any | None:
    """A new verified and ACTIVE account, linked to the subject; None if it was refused, for example for a taken address.

    Account and link are stored together: without the link nobody could use the account, and it would keep the address
    from its owner. It gets a random password that nobody knows: login is via Google.

    The audit row of the account is written at once: a later step can fail, and nobody need come for the code. It says
    that the address is verified too, which has no row of its own here.

    An address that no operator admitted gets none (WS-14.F7), and the app hears ``account_unavailable``: the person has
    proved the address, so the answer tells nobody else anything.
    """
    password_hash = await svc.password_service.hash_password_async(secrets.token_urlsafe(32))
    result = await svc.user_service.create_user(
        email=address,
        password_hash=password_hash,
        display_name=_google_display_name(identity, address),
        send_verification_email=False,  # Google has proved the address
        external_identity=ExternalIdentity(_GOOGLE, identity.provider_user_id),
    )
    if result.success:
        await _audit_account(AuditOutcome.SUCCESS, "account_created", action=_CALLBACK, user_id=result.user.user_id)
        return await _mark_email_verified(svc, result.user)
    if result.error_code == NOT_ADMITTED:
        await _audit_account(AuditOutcome.DENIED, "address_not_admitted", action=_CALLBACK, user_id=None)
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="This address may not register")
    if result.user_id is not None:  # the insert was begun, and its answer may be all that was lost
        await _audit_unconfirmed_account(svc, identity, result.user_id)
    return None


async def _audit_unconfirmed_account(svc: Any, identity: GoogleIdentity, user_id: UUID) -> None:
    """The one row of an account whose insert failed: made when the link leads to it, else an error."""
    outcome, reason_code = AuditOutcome.ERROR, "registration_unavailable"
    try:
        if await svc.oauth_account_repository.get_user_id(_GOOGLE, identity.provider_user_id) == user_id:
            outcome, reason_code = AuditOutcome.SUCCESS, "account_created"
    except Exception as exc:  # the caller asks again, and answers for it
        logger.warning("google_oauth_account_unconfirmed", user_id=str(user_id), error_type=type(exc).__name__)
    finally:
        await _audit_account(outcome, reason_code, action=_CALLBACK, user_id=user_id)


def _account_not_created() -> HTTPException:
    return HTTPException(
        status_code=status.HTTP_400_BAD_REQUEST, detail="Failed to create user from Google identity",
    )


async def _mark_email_verified(svc: Any, user: Any) -> Any:
    """The stored user, now verified; 403 if the account was deleted since it was read."""
    try:
        return await _verify_address(svc, user.user_id, action=_CALLBACK, second_look=False)
    except EntityNotFoundError:
        # Not recreated here: this request overlapped the deletion. A new sign-in creates a new account.
        raise _account_deleted(user.user_id) from None


async def _verify_address(svc: Any, user_id: UUID, *, action: str, second_look: bool) -> Any:
    """The stored user, now verified. Without an answer the address may be verified all the same, and a row says so.

    ``second_look``: no row when the store then says that it is not verified. The callback does without: the database can
    finish the statement after that look, and its other row names nobody.
    """
    async def is_verified() -> bool:
        current = await svc.user_repository.get_by_id(user_id)
        return current is None or not _is_unverified(current)  # an account that has ended no longer tells

    try:
        return await svc.user_repository.mark_email_verified(user_id)
    except EntityNotFoundError:
        raise
    except BaseException as exc:
        write_row = functools.partial(
            _audit_account, AuditOutcome.ERROR, "email_verification_unavailable", action=action, user_id=user_id)
        await (_audit_unless_absent(exc, is_verified, write_row) if second_look else write_row())
        raise


async def _audit_unless_absent(
    exc: BaseException, is_stored: Callable[[], Awaitable[bool]], write_row: Callable[[], Awaitable[None]],
) -> None:
    """The row of a change whose store call ended in ``exc``, unless a second look finds that it was not made.

    No look for a cancelled request. A look that fails, hangs or is cancelled itself leaves the doubt, and so the row.
    Only for the link route: a change that the database finishes after the look has no row of its own there. The row of the
    sign-in names the account and the store that did not answer (``_audited_link``).
    """
    absent = False
    try:
        if not isinstance(exc, asyncio.CancelledError):
            async with asyncio.timeout(_SECOND_LOOK_SECONDS):
                absent = not await is_stored()
    except Exception as error:
        logger.warning("google_oauth_change_unconfirmed", error_type=type(error).__name__)
    finally:
        if not absent:
            await write_row()
