"""Sprint 8: Google OAuth2 provider for user-service.

Thin wrapper around the Google OAuth 2.0 + OpenID Connect flow:

    1. Build the authorization URL with a state nonce + PKCE code verifier.
    2. Exchange the code + verifier at the token endpoint.
    3. Verify the returned id_token with Google's public keys.
    4. Return a ``GoogleIdentity`` that the user-service wires up to either
       an existing local account (by email) or a new one.

No network calls are made in unit tests: ``exchange_code_for_tokens`` and
``JWKSCache`` take the ``httpx`` client from their caller, and the endpoints
and the issuer are settings (MVP-222).

Design note: we do not use ``authlib`` here because the surface we need
is small and a hand-rolled client keeps the dependency footprint low.
In production we still install ``authlib`` (requirements.txt) so
services that need a more complete OAuth story can use it; this module
is the user-service's minimal implementation.
"""
from __future__ import annotations

import asyncio
import base64
import hashlib
import hmac
import re
import secrets
import time
from dataclasses import dataclass
from typing import Any, Callable
from urllib.parse import urlencode

import httpx
import jwt
import structlog

logger = structlog.get_logger(__name__)


# Google OIDC discovery endpoints (stable; change rarely)
GOOGLE_AUTH_URL = "https://accounts.google.com/o/oauth2/v2/auth"
GOOGLE_TOKEN_URL = "https://oauth2.googleapis.com/token"
GOOGLE_USERINFO_URL = "https://openidconnect.googleapis.com/v1/userinfo"
GOOGLE_JWKS_URL = "https://www.googleapis.com/oauth2/v3/certs"
GOOGLE_ISSUER = "https://accounts.google.com"


@dataclass(frozen=True)
class GoogleOAuthSettings:
    """Configuration for the Google OAuth 2.0 flow."""

    client_id: str
    client_secret: str
    redirect_uri: str
    scope: str = "openid email profile"
    authorize_url: str = GOOGLE_AUTH_URL
    token_url: str = GOOGLE_TOKEN_URL
    jwks_url: str = GOOGLE_JWKS_URL
    issuer: str = GOOGLE_ISSUER


@dataclass(frozen=True)
class AuthorizationRequest:
    """State captured at ``/oauth/google/start`` and recalled at callback."""

    url: str
    state: str
    code_verifier: str


@dataclass(frozen=True)
class GoogleIdentity:
    """Verified subject returned from a successful OAuth flow."""

    provider_user_id: str  # Google's stable ``sub`` claim
    email: str
    email_verified: bool
    name: str | None = None
    picture_url: str | None = None


def _generate_code_verifier() -> str:
    """RFC 7636 PKCE code verifier (43-128 unreserved chars)."""
    return base64.urlsafe_b64encode(secrets.token_bytes(32)).rstrip(b"=").decode()


def _code_challenge_from_verifier(code_verifier: str) -> str:
    """S256 PKCE challenge derived from the verifier."""
    digest = hashlib.sha256(code_verifier.encode()).digest()
    return base64.urlsafe_b64encode(digest).rstrip(b"=").decode()


def build_authorization_url(
    settings: GoogleOAuthSettings,
    *,
    state: str | None = None,
    code_verifier: str | None = None,
    nonce: str | None = None,
) -> AuthorizationRequest:
    """Construct the Google consent-screen URL for the ``/start`` endpoint.

    Args:
        settings: Google OAuth client config.
        state: CSRF nonce; generated if None. Must survive the round trip.
        code_verifier: PKCE verifier; generated if None. Must be retained
            by the caller (e.g. stored in a signed cookie or server-side
            session) for the callback to exchange.
        nonce: sent when given; the IdP repeats it in the id_token, where
            ``verify_id_token_async`` compares it (``expected_nonce``).

    Returns:
        An ``AuthorizationRequest`` containing the redirect URL plus the
        state + verifier the callback must present.
    """
    state = state or secrets.token_urlsafe(24)
    code_verifier = code_verifier or _generate_code_verifier()
    code_challenge = _code_challenge_from_verifier(code_verifier)

    params = {
        "response_type": "code",
        "client_id": settings.client_id,
        "redirect_uri": settings.redirect_uri,
        "scope": settings.scope,
        "state": state,
        "code_challenge": code_challenge,
        "code_challenge_method": "S256",
        "access_type": "offline",
        "prompt": "consent",
    }
    if nonce is not None:
        params["nonce"] = nonce
    url = f"{settings.authorize_url}?{urlencode(params)}"
    return AuthorizationRequest(url=url, state=state, code_verifier=code_verifier)


async def exchange_code_for_tokens(
    settings: GoogleOAuthSettings,
    *,
    code: str,
    code_verifier: str,
    http_client: Any,
) -> dict[str, Any]:
    """Exchange an authorization code for tokens at the Google token endpoint.

    Args:
        settings: Google OAuth client config.
        code: Authorization code from the callback query string.
        code_verifier: PKCE verifier stashed in /start.
        http_client: Anything implementing ``httpx.AsyncClient.post``. The
            caller owns its lifecycle; we don't create or close it here so
            the test suite can inject a mock.

    Returns:
        Parsed JSON body (should contain ``id_token`` and ``access_token``).

    Raises:
        RuntimeError: if Google returns a non-2xx response.
    """
    response = await http_client.post(
        settings.token_url,
        data={
            "grant_type": "authorization_code",
            "code": code,
            "client_id": settings.client_id,
            "client_secret": settings.client_secret,
            "redirect_uri": settings.redirect_uri,
            "code_verifier": code_verifier,
        },
        headers={"Accept": "application/json"},
    )
    if response.status_code // 100 != 2:
        logger.error("google_token_exchange_failed", status=response.status_code)
        raise RuntimeError(
            f"Google token exchange failed with status {response.status_code}"
        )
    return response.json()


def parse_id_token_payload(id_token: str) -> dict[str, Any]:
    """Decode the id_token payload segment WITHOUT signature verification.

    Callers must verify the signature separately (via google-auth's
    ``id_token.verify_oauth2_token``) before trusting any claim. This
    helper is used for diagnostic logging and to extract ``sub`` + ``email``
    when a real verification client is not available (e.g. unit tests).
    """
    import json

    parts = id_token.split(".")
    if len(parts) != 3:
        raise ValueError("malformed id_token: expected three dot-separated parts")
    payload_b64 = parts[1]
    padding = "=" * (-len(payload_b64) % 4)
    payload_bytes = base64.urlsafe_b64decode(payload_b64 + padding)
    return json.loads(payload_bytes)


def identity_from_id_token_payload(payload: dict[str, Any]) -> GoogleIdentity:
    """Map a verified id_token payload to a ``GoogleIdentity``.

    Assumes signature + issuer + audience checks have already passed
    (the caller is responsible). Missing ``sub`` or ``email`` raises.
    """
    provider_user_id = payload.get("sub")
    email = payload.get("email")
    if not provider_user_id or not email:
        raise ValueError(
            "id_token payload missing required claims: sub + email"
        )
    email_verified = payload.get("email_verified")
    return GoogleIdentity(
        provider_user_id=str(provider_user_id),
        email=str(email),
        email_verified=email_verified is True or email_verified == "true",  # bool("false") is True
        name=payload.get("name"),
        picture_url=payload.get("picture"),
    )


class EmailNotVerified(ValueError):
    """The id_token is good, but the IdP has not verified its email address."""


def _rejected(reason: str) -> ValueError:
    """The error for a refused id_token. ``reason`` is fixed text: it never repeats a value from the token."""
    logger.warning("google_id_token_rejected", reason=reason)
    return ValueError(f"id_token rejected: {reason}")


# How long fetched keys may be used, whatever ``Cache-Control: max-age`` says.
JWKS_MIN_LIFETIME_SECONDS = 60
JWKS_MAX_LIFETIME_SECONDS = 24 * 3600
_MAX_AGE = re.compile(r"(?:^|[\s,])max-age\s*=\s*(\d{1,10})", re.IGNORECASE)


class JWKSCache:
    """The IdP's RS256 signing keys, fetched without blocking the event loop and shared by every sign-in.

    Keys live for the answer's ``max-age`` (60 s to 24 h), else ``ttl_seconds``. An empty or expired cache always
    fetches; a ``kid`` that a live cache does not hold (a rotated key) fetches at most once per
    ``min_refresh_interval_seconds``. A failed fetch changes nothing: live keys stay, an expired key is never used.
    """

    def __init__(
        self,
        jwks_url: str,
        *,
        client_factory: Callable[[], httpx.AsyncClient],
        ttl_seconds: int = 3600,
        timeout_seconds: float = 5.0,
        min_refresh_interval_seconds: float = 60.0,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._url = jwks_url
        self._client_factory = client_factory
        self._ttl = ttl_seconds
        self._timeout = timeout_seconds
        self._min_refresh_interval = min_refresh_interval_seconds
        self._clock = clock
        self._lock = asyncio.Lock()
        self._keys: dict[str, Any] = {}
        self._expires_at = float("-inf")
        self._fetched_at = float("-inf")  # the start of the last fetch, failed ones too
        self._failures = 0

    async def get_signing_key(self, kid: str) -> Any:
        """The RSA public key named ``kid``. Raises ``ValueError`` when the IdP publishes none, or cannot be asked."""
        if (key := self._live_key(kid)) is not None:
            return key
        failures = self._failures
        async with self._lock:
            if (key := self._live_key(kid)) is not None:
                return key
            if self._failures != failures:
                # The fetch this call waited for failed. Trying again here would make each waiter sit out its own
                # time limit, one after the other.
                raise _rejected("the signing keys could not be fetched")
            now = self._clock()
            if now >= self._expires_at or now - self._fetched_at >= self._min_refresh_interval:
                await self._fetch(now)
            if (key := self._keys.get(kid)) is None:
                raise _rejected("no signing key for its kid")
            return key

    def _live_key(self, kid: str) -> Any | None:
        return self._keys.get(kid) if self._clock() < self._expires_at else None

    async def _fetch(self, now: float) -> None:
        self._fetched_at = now
        try:
            # httpx limits each phase of a request; this limits all of them together.
            async with asyncio.timeout(self._timeout), self._client_factory() as client:
                response = await client.get(self._url, headers={"Accept": "application/json"})
            if response.status_code != 200:
                raise ValueError(f"status {response.status_code}")
            keys = _signing_keys(response.json())
            if not keys:
                raise ValueError("no usable signing key")
        except Exception as e:
            self._failures += 1
            logger.warning("google_jwks_fetch_failed", error_type=type(e).__name__)
            raise _rejected("the signing keys could not be fetched") from None
        max_age = _MAX_AGE.search(response.headers.get("cache-control", ""))
        lifetime = (
            min(max(int(max_age[1]), JWKS_MIN_LIFETIME_SECONDS), JWKS_MAX_LIFETIME_SECONDS) if max_age else self._ttl
        )
        self._keys, self._expires_at = keys, now + lifetime


def _signing_keys(jwks: Any) -> dict[str, Any]:
    """The RS256 signing keys of a JWKS document by ``kid``. An entry that is none, or is broken, is left out."""
    keys: dict[str, Any] = {}
    for jwk in jwks["keys"]:
        try:
            if (
                jwk["kty"] == "RSA"
                and jwk.get("use", "sig") == "sig"
                and jwk.get("alg", "RS256") == "RS256"
                and isinstance(jwk["kid"], str)
            ):
                keys[jwk["kid"]] = jwt.PyJWK(jwk, algorithm="RS256").key
        except Exception as e:
            logger.warning("google_jwks_entry_skipped", error_type=type(e).__name__)
    return keys


async def verify_id_token_async(
    id_token: str,
    settings: GoogleOAuthSettings,
    *,
    jwks: JWKSCache,
    expected_nonce: str | None = None,
    leeway_seconds: int = 30,
) -> GoogleIdentity:
    """Verify a Google id_token's SIGNATURE and claims, then return the identity (REV-22, MVP-222).

    RS256 against the key that the token's ``kid`` names in ``jwks``; the audience is our ``client_id`` and no other;
    the issuer is ``settings.issuer``; not expired; the ``nonce`` is ``expected_nonce`` when one is given; and the
    email is verified. That last check runs last, so ``EmailNotVerified`` always speaks of a genuine token.

    Raises:
        ValueError: no signing key, a foreign issuer, a wrong nonce, no email.
        EmailNotVerified: everything else holds (a ``ValueError``).
        jwt.InvalidTokenError: the signature, the algorithm, the audience or a time claim is wrong, or one is missing.
    """
    try:
        kid = jwt.get_unverified_header(id_token).get("kid")
    except jwt.InvalidTokenError:
        raise _rejected("malformed") from None
    if not kid:
        raise _rejected("it names no signing key")

    claims = jwt.decode(
        id_token,
        await jwks.get_signing_key(kid),
        algorithms=["RS256"],
        audience=settings.client_id,
        leeway=leeway_seconds,
        options={"require": ["exp", "iat", "aud", "iss", "sub"], "strict_aud": True},
    )
    # Google issues either the bare host or the https form; accept both, reject anything else.
    issuers = (GOOGLE_ISSUER, "accounts.google.com") if settings.issuer == GOOGLE_ISSUER else (settings.issuer,)
    if claims["iss"] not in issuers:
        raise _rejected("unexpected issuer")
    if expected_nonce is not None:
        nonce = claims.get("nonce")
        if not nonce or not isinstance(nonce, str) or not hmac.compare_digest(nonce.encode(), expected_nonce.encode()):
            raise _rejected("unexpected nonce")
    identity = identity_from_id_token_payload(claims)
    if not identity.email_verified:
        raise EmailNotVerified("id_token email is not verified")
    return identity
