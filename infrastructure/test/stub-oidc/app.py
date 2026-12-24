"""Stub OpenID Connect provider standing in for Google on test stacks (MVP-039).

TEST ONLY: ``POST /__control/identity`` lets anyone who can reach the port choose who signs in. It runs from
docker-compose.test.yml on the internal network with no published port and is never deployed.

Signs RS256 id_tokens with a key made at each process start. Codes are single use and live 60 seconds. PKCE (S256),
the scope and the redirect_uri (the container registers its own; exact match) are checked, so a client that gets
one wrong fails here as it would at Google. Nothing is logged: no code, token or secret (the container also runs
uvicorn with --no-access-log).
"""

import base64
import hashlib
import hmac
import json
import os
import secrets
import time
from typing import Annotated
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

import jwt
from cryptography.hazmat.primitives.asymmetric import rsa
from fastapi import FastAPI, Form
from fastapi.responses import JSONResponse, RedirectResponse
from jwt.algorithms import RSAAlgorithm
from pydantic import BaseModel, Field, StrictBool

CODE_TTL_SECONDS = 60
TOKEN_TTL_SECONDS = 3600
SCOPES = ("openid", "email", "profile")   # any other scope is refused, so a misspelled one is not ignored


class Identity(BaseModel):
    sub: str = Field(min_length=1)
    email: str = Field(min_length=1)
    email_verified: StrictBool


def _b64(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode("ascii")


def _same(given: str, expected: str) -> bool:
    return hmac.compare_digest(given.encode(), expected.encode())


def _error(error: str, status: int = 400) -> JSONResponse:
    return JSONResponse({"error": error}, status_code=status)


def create_app(*, issuer: str, client_id: str, client_secret: str,
               redirect_uris: frozenset[str] | None = None) -> FastAPI:
    """``redirect_uris`` are the client's registered callbacks; None (in-process tests only) accepts any http(s) URL."""
    expected_client_id, expected_secret = client_id, client_secret
    app = FastAPI(title="stub-oidc (TEST ONLY)", docs_url=None, redoc_url=None, openapi_url=None)

    key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    jwk = RSAAlgorithm.to_jwk(key.public_key(), as_dict=True)
    # RFC 7638: the kid is the SHA-256 thumbprint of the required members, sorted, without spaces
    kid = _b64(hashlib.sha256(json.dumps({"e": jwk["e"], "kty": "RSA", "n": jwk["n"]},
                                         separators=(",", ":"), sort_keys=True).encode()).digest())
    jwks = {"keys": [{"kty": "RSA", "n": jwk["n"], "e": jwk["e"], "kid": kid, "alg": "RS256", "use": "sig"}]}

    identity: Identity | None = None
    codes: dict[str, dict] = {}   # every handler is async and never awaits, so no lock is needed

    @app.post("/__control/identity")
    async def set_identity(body: Identity) -> dict:
        nonlocal identity
        identity = body
        return {"ok": True}

    @app.get("/authorize")
    async def authorize_request(client_id: str = "", redirect_uri: str = "", state: str = "",
                                nonce: str | None = None, response_type: str = "", scope: str = "",
                                code_challenge: str | None = None, code_challenge_method: str | None = None):
        # a bad request is answered here and never redirected (RFC 6749 4.1.2.1)
        if not _same(client_id, expected_client_id):
            return _error("invalid_client")
        if redirect_uris is not None and redirect_uri not in redirect_uris:
            return _error("redirect_uri_mismatch")
        target = urlsplit(redirect_uri)
        if target.scheme not in ("http", "https") or not target.netloc or target.fragment:
            return _error("invalid_request")
        if response_type != "code":
            return _error("unsupported_response_type")
        scopes = frozenset(scope.split())
        if not scopes <= set(SCOPES):
            return _error("invalid_scope")
        if "openid" not in scopes:   # without it there is no id_token to sign in with
            return _error("invalid_request")
        if (code_challenge or code_challenge_method) and not (code_challenge and code_challenge_method == "S256"):
            return _error("invalid_request")
        if identity is None:
            return _error("no_identity_set")
        now = time.monotonic()
        for old in [c for c, grant in codes.items() if grant["expires"] < now]:
            del codes[old]
        code = secrets.token_urlsafe(32)
        codes[code] = {"identity": identity, "redirect_uri": redirect_uri, "nonce": nonce,
                       "scopes": scopes, "challenge": code_challenge, "expires": now + CODE_TTL_SECONDS}
        query = [*parse_qsl(target.query, keep_blank_values=True), ("code", code), ("state", state)]
        return RedirectResponse(urlunsplit(target._replace(query=urlencode(query))), status_code=302)

    @app.post("/token")
    async def token(grant_type: Annotated[str, Form()] = "", code: Annotated[str, Form()] = "",
                    client_id: Annotated[str, Form()] = "", client_secret: Annotated[str, Form()] = "",
                    redirect_uri: Annotated[str, Form()] = "", code_verifier: Annotated[str, Form()] = ""):
        # the client first: a refused client does not use the code up
        if not (_same(client_id, expected_client_id) & _same(client_secret, expected_secret)):
            return _error("invalid_client", 401)
        if grant_type != "authorization_code":
            return _error("unsupported_grant_type")
        grant = codes.pop(code, None)   # single use, whatever happens next
        if grant is None or grant["expires"] < time.monotonic() or redirect_uri != grant["redirect_uri"]:
            return _error("invalid_grant")
        if grant["challenge"] is None:
            if code_verifier:   # PKCE downgrade: the code was issued without a challenge
                return _error("invalid_grant")
        elif not _same(_b64(hashlib.sha256(code_verifier.encode()).digest()), grant["challenge"]):
            return _error("invalid_grant")
        now = int(time.time())
        claims = {"iss": issuer, "aud": expected_client_id, "iat": now, "exp": now + TOKEN_TTL_SECONDS,
                  "sub": grant["identity"].sub}
        if "email" in grant["scopes"]:
            claims |= {"email": grant["identity"].email, "email_verified": grant["identity"].email_verified}
        if grant["nonce"] is not None:
            claims["nonce"] = grant["nonce"]
        return JSONResponse({"access_token": secrets.token_urlsafe(32), "token_type": "Bearer",
                             "expires_in": TOKEN_TTL_SECONDS,
                             "id_token": jwt.encode(claims, key, algorithm="RS256", headers={"kid": kid})},
                            headers={"Cache-Control": "no-store"})

    @app.get("/jwks")
    async def keys() -> dict:
        return jwks

    @app.get("/.well-known/openid-configuration")
    async def discovery() -> dict:
        return {"issuer": issuer, "authorization_endpoint": f"{issuer}/authorize",
                "token_endpoint": f"{issuer}/token", "jwks_uri": f"{issuer}/jwks", "scopes_supported": list(SCOPES),
                "response_types_supported": ["code"], "subject_types_supported": ["public"],
                "id_token_signing_alg_values_supported": ["RS256"], "code_challenge_methods_supported": ["S256"],
                "token_endpoint_auth_methods_supported": ["client_secret_post"]}

    return app


def create_app_from_env() -> FastAPI:
    """The container's factory: every setting is required, so a half-configured stub does not start."""
    names = ("STUB_OIDC_ISSUER", "GOOGLE_OAUTH_CLIENT_ID", "GOOGLE_OAUTH_CLIENT_SECRET", "STUB_OIDC_REDIRECT_URIS")
    values = [os.environ.get(name, "").strip() for name in names]
    missing = [name for name, value in zip(names, values, strict=True) if not value]
    if missing:
        raise RuntimeError(f"stub-oidc: set {', '.join(missing)}")
    return create_app(issuer=values[0], client_id=values[1], client_secret=values[2],
                      redirect_uris=frozenset(values[3].split()))   # separated by spaces
