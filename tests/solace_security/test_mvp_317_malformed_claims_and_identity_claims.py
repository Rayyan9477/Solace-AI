"""MVP-317: validly signed tokens with a non-enum type or no exp give 401, not 500.
Also surfaces the IF-17 identity claims (sid, amr, mfa, cns) that WS-08 mints from W2."""
from __future__ import annotations

import time

import jwt
import pytest
from fastapi import HTTPException
from fastapi.security import HTTPAuthorizationCredentials

from solace_security import middleware as mw
from solace_security.auth import AuthSettings, InMemoryTokenBlacklist, JWTManager

SECRET = "test-secret-key-32-bytes-long!!!"


class _FakeURL:
    path = "/api/v1/x"


class _FakeRequest:
    url = _FakeURL()


def _manager() -> JWTManager:
    return JWTManager(AuthSettings(secret_key=SECRET), token_blacklist=InMemoryTokenBlacklist())


def _sign(**claims) -> str:
    now = int(time.time())
    base = {"sub": "u-1", "jti": "j-1", "iat": now, "exp": now + 600, "iss": "solace-ai", "aud": "solace-ai-api"}
    base.update(claims)
    return jwt.encode({k: v for k, v in base.items() if v is not None}, SECRET, algorithm="HS256")


@pytest.mark.parametrize("claims", [{"type": "password_reset"}, {"type": "reauth"}, {"type": "access", "exp": None}])
def test_malformed_but_signed_token_is_a_failure_result_not_an_exception(claims):
    result = _manager().validate_access_token(_sign(**claims))
    assert result.success is False
    assert result.error_code == "INVALID_TOKEN"


@pytest.mark.asyncio
async def test_get_current_user_maps_malformed_claims_to_401(monkeypatch):
    manager = _manager()
    monkeypatch.setattr(mw, "_get_jwt_manager", lambda: manager)
    creds = HTTPAuthorizationCredentials(scheme="Bearer", credentials=_sign(type="password_reset"))
    with pytest.raises(HTTPException) as exc:
        await mw.get_current_user(_FakeRequest(), creds)
    assert exc.value.status_code == 401
    assert exc.value.detail == "Malformed token claims"  # fixed text: no ValidationError text, no claim value
    assert "password_reset" not in str(exc.value.detail) and "validation error" not in str(exc.value.detail)


@pytest.mark.asyncio
async def test_identity_claims_are_surfaced(monkeypatch):
    manager = _manager()
    monkeypatch.setattr(mw, "_get_jwt_manager", lambda: manager)
    token = _sign(type="access", roles=["clinician"], sid="5b1d7c2e-0000-4000-8000-000000000001",
                  amr=["pwd", "otp"], mfa=True, cns={"ok": True, "version": "2026-10"})
    creds = HTTPAuthorizationCredentials(scheme="Bearer", credentials=token)
    user = await mw.get_current_user(_FakeRequest(), creds)
    assert user.session_id == "5b1d7c2e-0000-4000-8000-000000000001"
    assert user.amr == ["pwd", "otp"]
    assert user.mfa is True
    assert user.cns == {"ok": True, "version": "2026-10"}
    assert user.via_service is None


def test_service_token_round_trip_is_unchanged():
    manager = _manager()
    assert manager.decode_token_sync(manager.create_service_token("safety-service")).success is True
