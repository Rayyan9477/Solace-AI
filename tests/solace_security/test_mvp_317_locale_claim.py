"""D-29: the access token's `loc` claim reaches AuthenticatedUser.locale unchanged; service tokens carry none."""
from __future__ import annotations

import time
from uuid import uuid4

import jwt
import pytest
from fastapi import HTTPException
from fastapi.security import HTTPAuthorizationCredentials
from structlog.testing import capture_logs

from solace_common.request_context import reset_current_user_id
from solace_security import middleware as mw
from solace_security.auth import AuthSettings, InMemoryTokenBlacklist, JWTManager, TokenPayload, TokenType
from solace_security.service_auth import ServiceAuthSettings, ServiceTokenManager

SECRET = "test-secret-key-32-bytes-long!!!"


class _FakeURL:
    path = "/api/v1/x"


class _FakeRequest:
    url = _FakeURL()


@pytest.fixture
def manager(monkeypatch) -> JWTManager:
    m = JWTManager(AuthSettings(secret_key=SECRET), token_blacklist=InMemoryTokenBlacklist())
    monkeypatch.setattr(mw, "_get_jwt_manager", lambda: m)
    yield m
    reset_current_user_id()


def _creds(token: str) -> HTTPAuthorizationCredentials:
    return HTTPAuthorizationCredentials(scheme="Bearer", credentials=token)


def _sign(**claims) -> str:
    now = int(time.time())
    base = {"sub": "u-1", "jti": "j-1", "iat": now, "exp": now + 600, "iss": "solace-ai", "aud": "solace-ai-api",
            "type": "access"}
    base.update(claims)
    return jwt.encode({k: v for k, v in base.items() if v is not None}, SECRET, algorithm="HS256")


@pytest.mark.asyncio
@pytest.mark.parametrize("loc", ["en-US", "fr-FR", "und", "not-a-locale", " EN_us ", ""])
async def test_d29_loc_claim_reaches_the_principal_unchanged(manager, loc):
    user = await mw.get_current_user(_FakeRequest(), _creds(_sign(loc=loc)))
    assert user.locale == loc  # no defaulting or validation here: solace_clinical.resolve_locale owns the policy


@pytest.mark.asyncio
async def test_d29_missing_loc_claim_is_none_not_a_default(manager):
    user = await mw.get_current_user(_FakeRequest(), _creds(_sign()))
    assert user.locale is None


@pytest.mark.asyncio
@pytest.mark.parametrize("loc", [7, True, ["en-US"], {"tag": "en-US"}], ids=["int", "bool", "list", "object"])
async def test_d29_a_loc_that_is_not_a_string_is_a_malformed_token(manager, loc):
    with pytest.raises(HTTPException) as exc:
        await mw.get_current_user(_FakeRequest(), _creds(_sign(loc=loc)))
    assert exc.value.status_code == 401
    assert exc.value.detail == "Malformed token claims"


def test_d29_from_payload_maps_loc_for_the_websocket_path():
    payload = TokenPayload(sub="u-1", type=TokenType.ACCESS, exp=int(time.time()) + 600, loc="pt-BR")
    assert mw.AuthenticatedUser.from_payload(payload).locale == "pt-BR"
    assert mw.AuthenticatedUser(user_id="u-1", token_type=TokenType.ACCESS).locale is None


def test_d29_service_tokens_carry_no_locale(manager):
    result = manager.decode_token_sync(manager.create_service_token("orchestrator-service"))
    assert result.success is True and result.payload.loc is None


@pytest.mark.asyncio
async def test_d29_an_obo_principal_has_no_locale(manager):
    uid = uuid4()
    tokens = ServiceTokenManager(AuthSettings(secret_key=SECRET),
                                 ServiceAuthSettings(service_name="orchestrator-service"))
    obo = tokens.create_service_token("orchestrator-service", on_behalf_of=str(uid)).token
    claims = jwt.decode(obo, SECRET, algorithms=["HS256"], options={"verify_aud": False})
    with_loc = jwt.encode({**claims, "loc": "fr-FR"}, SECRET, algorithm="HS256")  # no issuer mints this
    for token in (obo, with_loc):
        user = await mw.get_current_user(_FakeRequest(), _creds(token))
        assert (user.user_id, user.via_service, user.locale) == (str(uid), "orchestrator-service", None)


@pytest.mark.asyncio
async def test_d29_the_locale_is_not_logged(manager):
    with capture_logs() as logs:
        await mw.get_current_user(_FakeRequest(), _creds(_sign(loc="xx-Marker")))
    assert any(entry["event"] == "user_authenticated" for entry in logs)
    assert "xx-Marker" not in repr(logs)
