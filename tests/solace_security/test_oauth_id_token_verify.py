"""C.3b / REV-22 — Google id_token SIGNATURE verification.

The prior helper decoded the id_token payload without verifying the signature, and no
caller verified it separately — so a forged/tampered id_token would be trusted. This
covers verify_id_token_async: RS256 signature (keys from a JWKSCache) + audience
+ issuer + expiry + verified-email. Full OAuth start/callback endpoints remain deferred
(need live Google), but the security-critical verification is implemented + tested now.
"""
from __future__ import annotations

import importlib.util
import json
import sys
import time
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_ROOT / "src"))

import httpx
import jwt
import pytest
from cryptography.hazmat.primitives.serialization import load_pem_public_key

from solace_security.keys import generate_rsa_keypair


def _load_oauth():
    # oauth_google.py has no relative imports -> load it standalone (avoids the repo-root
    # `infrastructure` package colliding with user-service's `infrastructure`).
    path = _ROOT / "services" / "user-service" / "src" / "infrastructure" / "oauth_google.py"
    spec = importlib.util.spec_from_file_location("oauth_google_under_test", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod  # dataclasses needs the module registered during class creation
    spec.loader.exec_module(mod)
    return mod


oauth = _load_oauth()
SETTINGS = oauth.GoogleOAuthSettings(
    client_id="my-client-id", client_secret="s", redirect_uri="https://app/callback"
)


def _id_token(priv: str, kid: str, **overrides) -> str:
    now = int(time.time())
    claims = {
        "sub": "google-123", "email": "user@example.com", "email_verified": True,
        "iss": "https://accounts.google.com", "aud": "my-client-id",
        "exp": now + 3600, "iat": now, "name": "Test User",
    }
    claims.update(overrides)
    return jwt.encode(claims, priv, algorithm="RS256", headers={"kid": kid})


def _jwks(pub: str, kid: str):
    """A cache on a key endpoint that serves this one public key."""
    jwk = {**json.loads(jwt.algorithms.RSAAlgorithm.to_jwk(load_pem_public_key(pub.encode()))), "kid": kid}
    transport = httpx.MockTransport(lambda request: httpx.Response(200, json={"keys": [jwk]}))
    return oauth.JWKSCache(SETTINGS.jwks_url, client_factory=lambda: httpx.AsyncClient(transport=transport))


async def test_valid_id_token_returns_identity():
    priv, pub, kid = generate_rsa_keypair("g1")
    token = _id_token(priv, kid)
    identity = await oauth.verify_id_token_async(token, SETTINGS, jwks=_jwks(pub, kid))
    assert identity.provider_user_id == "google-123"
    assert identity.email == "user@example.com"
    assert identity.email_verified is True


async def test_tampered_signature_rejected():
    # signed with a DIFFERENT key than the endpoint serves -> signature fails
    priv_attacker, _pub_a, kid = generate_rsa_keypair("g1")
    _priv_real, pub_real, _ = generate_rsa_keypair("g1")
    token = _id_token(priv_attacker, kid)
    with pytest.raises(jwt.InvalidSignatureError):
        await oauth.verify_id_token_async(token, SETTINGS, jwks=_jwks(pub_real, kid))


async def test_wrong_audience_rejected():
    priv, pub, kid = generate_rsa_keypair("g1")
    token = _id_token(priv, kid, aud="some-other-client")
    with pytest.raises(jwt.InvalidAudienceError):
        await oauth.verify_id_token_async(token, SETTINGS, jwks=_jwks(pub, kid))


async def test_wrong_issuer_rejected():
    priv, pub, kid = generate_rsa_keypair("g1")
    token = _id_token(priv, kid, iss="https://evil.example")
    with pytest.raises(ValueError):
        await oauth.verify_id_token_async(token, SETTINGS, jwks=_jwks(pub, kid))


async def test_expired_token_rejected():
    priv, pub, kid = generate_rsa_keypair("g1")
    now = int(time.time())
    token = _id_token(priv, kid, exp=now - 100, iat=now - 200)
    with pytest.raises(jwt.ExpiredSignatureError):
        await oauth.verify_id_token_async(token, SETTINGS, jwks=_jwks(pub, kid))


async def test_unverified_email_rejected():
    priv, pub, kid = generate_rsa_keypair("g1")
    token = _id_token(priv, kid, email_verified=False)
    with pytest.raises(ValueError):
        await oauth.verify_id_token_async(token, SETTINGS, jwks=_jwks(pub, kid))


async def test_bare_host_issuer_accepted():
    priv, pub, kid = generate_rsa_keypair("g1")
    token = _id_token(priv, kid, iss="accounts.google.com")
    identity = await oauth.verify_id_token_async(token, SETTINGS, jwks=_jwks(pub, kid))
    assert identity.provider_user_id == "google-123"
