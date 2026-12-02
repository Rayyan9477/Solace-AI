"""MVP-314 / MVP-021 (supporting): obo acceptance and receiver-side service permissions (IF-04)."""
from __future__ import annotations

import time
from uuid import uuid4

import jwt
import pytest
from fastapi import Depends, FastAPI, HTTPException
from fastapi.security import HTTPAuthorizationCredentials
from fastapi.testclient import TestClient

from solace_common.request_context import get_current_user_id, reset_current_user_id
from solace_security import middleware as mw
from solace_security.auth import AuthSettings, InMemoryTokenBlacklist, JWTManager, TokenType
from solace_security.middleware import (
    AuthenticatedService, find_unguarded_service_routes, get_current_service, require_service_permission,
)
from solace_security.service_auth import (
    SERVICE_PERMISSIONS, ServiceAuthSettings, ServiceIdentity, ServicePermission, ServiceTokenManager,
)

SECRET = "test-secret-key-32-bytes-long!!!"


class _URL:
    path = "/api/v1/x"


class _Req:
    url = _URL()


@pytest.fixture
def manager(monkeypatch) -> JWTManager:
    m = JWTManager(AuthSettings(secret_key=SECRET), token_blacklist=InMemoryTokenBlacklist())
    monkeypatch.setattr(mw, "_get_jwt_manager", lambda: m)
    return m


def _creds(token: str) -> HTTPAuthorizationCredentials:
    return HTTPAuthorizationCredentials(scheme="Bearer", credentials=token)


def _obo(uid=None, service="orchestrator-service") -> str:
    tm = ServiceTokenManager(AuthSettings(secret_key=SECRET), ServiceAuthSettings(service_name=service))
    return tm.create_service_token(service, on_behalf_of=str(uid or uuid4())).token


@pytest.mark.asyncio
async def test_get_current_user_accepts_orchestrator_obo_token(manager):
    reset_current_user_id()
    uid = uuid4()
    user = await mw.get_current_user(_Req(), _creds(_obo(uid)))
    assert user.user_id == str(uid)
    assert user.via_service == "orchestrator-service"
    assert user.roles == ["user"]
    assert user.token_type == TokenType.SERVICE
    assert get_current_user_id() == str(uid)
    reset_current_user_id()


@pytest.mark.asyncio
async def test_obo_from_a_service_without_act_for_user_is_rejected(manager):
    token = manager.create_service_token("therapy-service", extra_metadata={"obo_sub": str(uuid4())})
    with pytest.raises(HTTPException) as exc:
        await mw.get_current_user(_Req(), _creds(token))
    assert exc.value.status_code == 401


@pytest.mark.asyncio
async def test_plain_service_token_and_long_lived_obo_are_rejected(manager):
    plain = manager.create_service_token("orchestrator-service")
    long_lived = manager.create_service_token(
        "orchestrator-service", expire_minutes=60, extra_metadata={"obo_sub": str(uuid4())})
    for token in (plain, long_lived):
        with pytest.raises(HTTPException) as exc:
            await mw.get_current_user(_Req(), _creds(token))
        assert exc.value.status_code == 401


@pytest.mark.asyncio
async def test_get_current_service_resolves_permissions_receiver_side(manager):
    forged = manager.create_service_token("memory-service", permissions=["service:escalate"])
    service = await mw.get_current_service(_Req(), _creds(forged))
    assert service.service_name == "memory-service"
    assert sorted(service.permissions) == sorted(p.value for p in SERVICE_PERMISSIONS[ServiceIdentity.MEMORY])
    assert "service:escalate" not in service.permissions


@pytest.mark.asyncio
async def test_unknown_service_identity_is_rejected(manager):
    now = int(time.time())
    token = jwt.encode({"sub": "service:config-service", "type": "service", "jti": "j", "iat": now, "exp": now + 300,
                        "iss": "solace-ai", "aud": "solace-ai-api", "metadata": {"service_name": "config-service"}},
                       SECRET, algorithm="HS256")
    with pytest.raises(HTTPException) as exc:
        await mw.get_current_service(_Req(), _creds(token))
    assert exc.value.status_code == 401


@pytest.mark.asyncio
async def test_obo_service_principal_carries_on_behalf_of(manager):
    uid = uuid4()
    service = await mw.get_current_service(_Req(), _creds(_obo(uid)))
    assert service.on_behalf_of == str(uid)


def _app() -> FastAPI:
    app = FastAPI()

    @app.post("/escalate")
    async def escalate(s: AuthenticatedService = Depends(
            require_service_permission(ServicePermission.TRIGGER_ESCALATION.value))):
        return {"service": s.service_name}

    @app.post("/check")
    async def check(s: AuthenticatedService = Depends(require_service_permission(ServicePermission.READ_SAFETY.value))):
        return {"service": s.service_name}

    @app.get("/open-status")
    async def open_status(s: AuthenticatedService = Depends(get_current_service)):
        return {"ok": True}

    return app


def test_claimed_but_ungranted_permission_is_denied(manager):
    forged = manager.create_service_token("memory-service", permissions=["service:escalate"])
    response = TestClient(_app()).post("/escalate", headers={"Authorization": f"Bearer {forged}"})
    assert response.status_code == 403


def test_require_service_permission_honours_dependency_overrides():
    app = _app()
    app.dependency_overrides[get_current_service] = lambda: AuthenticatedService(
        service_name="orchestrator-service", permissions=[ServicePermission.READ_SAFETY.value])
    client = TestClient(app)
    assert client.post("/check").status_code == 200
    assert client.post("/escalate").status_code == 403


def test_find_unguarded_service_routes_lists_only_unguarded_routes():
    assert find_unguarded_service_routes(_app()) == ["GET /open-status"]


# --- Supporting cases beyond the brief's eight (same contract, edges a reviewer will probe) ---

_OBO_REJECTION_DETAILS = {"Invalid token", "Invalid token type"}


def _signed(*, sub: str, metadata: dict, iat_offset: int = 0, lifetime: int = 300, token_type: str = "service") -> str:
    iat = int(time.time()) + iat_offset
    return jwt.encode({"sub": sub, "type": token_type, "jti": str(uuid4()), "iat": iat, "exp": iat + lifetime,
                       "iss": "solace-ai", "aud": "solace-ai-api", "metadata": metadata}, SECRET, algorithm="HS256")


@pytest.mark.asyncio
async def test_obo_token_whose_service_name_claim_disagrees_with_sub_is_rejected(manager):
    reset_current_user_id()
    uid = str(uuid4())
    for metadata in ({"service_name": "memory-service", "obo_sub": uid}, {"obo_sub": uid}):
        token = _signed(sub="service:orchestrator-service", metadata=metadata)
        for dependency in (mw.get_current_user, mw.get_current_service):
            with pytest.raises(HTTPException) as exc:
                await dependency(_Req(), _creds(token))
            assert exc.value.status_code == 401
    assert get_current_user_id() is None


@pytest.mark.asyncio
async def test_obo_subject_that_is_not_a_uuid_is_rejected_without_echoing_it(manager):
    reset_current_user_id()
    token = manager.create_service_token(
        "orchestrator-service", expire_minutes=5, extra_metadata={"obo_sub": "patient@example.test"})
    for dependency in (mw.get_current_user, mw.get_current_service):
        with pytest.raises(HTTPException) as exc:
            await dependency(_Req(), _creds(token))
        assert exc.value.status_code == 401
        assert exc.value.detail in _OBO_REJECTION_DETAILS
        assert "example.test" not in str(exc.value.detail)
    assert get_current_user_id() is None


@pytest.mark.asyncio
async def test_obo_lifetime_bound_allows_the_configured_clock_skew_and_no_more(manager):
    uid = str(uuid4())
    metadata = {"service_name": "orchestrator-service", "obo_sub": uid}
    at_bound = _signed(sub="service:orchestrator-service", metadata=metadata, iat_offset=-10, lifetime=300 + 30)
    user = await mw.get_current_user(_Req(), _creds(at_bound))
    assert user.user_id == uid
    over_bound = _signed(sub="service:orchestrator-service", metadata=metadata, iat_offset=-10, lifetime=300 + 31)
    for dependency in (mw.get_current_user, mw.get_current_service):
        with pytest.raises(HTTPException) as exc:
            await dependency(_Req(), _creds(over_bound))
        assert exc.value.status_code == 401
    reset_current_user_id()


@pytest.mark.asyncio
async def test_get_current_user_rejects_refresh_and_api_key_tokens(manager):
    for token in (manager.create_refresh_token(str(uuid4())), manager.create_api_key(str(uuid4()), "k")):
        with pytest.raises(HTTPException) as exc:
            await mw.get_current_user(_Req(), _creds(token))
        assert exc.value.status_code == 401


@pytest.mark.asyncio
async def test_get_current_service_rejects_obo_claim_from_a_service_without_act_for_user(manager):
    reset_current_user_id()
    # Minted inside the obo TTL so only the act_for_user grant check can refuse it (fix round 1, W074-SEC-1).
    token = manager.create_service_token(
        "therapy-service", expire_minutes=5, extra_metadata={"obo_sub": str(uuid4())})
    with pytest.raises(HTTPException) as exc:
        await mw.get_current_service(_Req(), _creds(token))
    assert exc.value.status_code == 401
    assert get_current_user_id() is None


@pytest.mark.asyncio
async def test_obo_on_get_current_service_sets_the_rls_user_and_plain_token_does_not(manager):
    reset_current_user_id()
    plain = await mw.get_current_service(_Req(), _creds(manager.create_service_token("safety-service")))
    assert plain.on_behalf_of is None
    assert get_current_user_id() is None
    uid = uuid4()
    obo = await mw.get_current_service(_Req(), _creds(_obo(uid)))
    assert obo.service_name == "orchestrator-service"
    assert ServicePermission.ACT_FOR_USER.value in obo.permissions
    assert get_current_user_id() == str(uid)
    reset_current_user_id()


@pytest.mark.asyncio
async def test_access_token_still_gives_the_user(manager):
    reset_current_user_id()
    token = manager.create_access_token("user-abc", roles=["clinician"])
    user = await mw.get_current_user(_Req(), _creds(token))
    assert user.user_id == "user-abc"
    assert user.token_type == TokenType.ACCESS
    assert user.roles == ["clinician"]
    assert user.via_service is None
    assert get_current_user_id() == "user-abc"
    reset_current_user_id()


def test_require_service_permission_marks_its_dependency_and_refuses_an_empty_guard():
    guard = require_service_permission(ServicePermission.READ_USER.value, ServicePermission.READ_SAFETY.value)
    assert guard.__solace_service_permissions__ == (
        ServicePermission.READ_USER.value, ServicePermission.READ_SAFETY.value)
    with pytest.raises(ValueError):
        require_service_permission()


def test_find_unguarded_service_routes_walks_routers_nested_dependencies_websockets_and_mounts():
    from fastapi import APIRouter, WebSocket

    app = FastAPI()
    guarded_router = APIRouter(dependencies=[Depends(require_service_permission(ServicePermission.READ_USER.value))])

    @guarded_router.get("/internal/guarded")
    async def guarded(s: AuthenticatedService = Depends(get_current_service)):
        return {}

    async def _wrapped(s: AuthenticatedService = Depends(get_current_service)) -> AuthenticatedService:
        return s

    @app.put("/nested")
    async def nested(s: AuthenticatedService = Depends(_wrapped)):
        return {}

    @app.websocket("/ws")
    async def ws(websocket: WebSocket, s: AuthenticatedService = Depends(get_current_service)):
        await websocket.close()

    @app.get("/user-only")
    async def user_only(u: mw.AuthenticatedUser = Depends(mw.get_current_user)):
        return {}

    sub_app = FastAPI()

    @sub_app.delete("/purge")
    async def purge(s: AuthenticatedService = Depends(get_current_service)):
        return {}

    app.include_router(guarded_router)
    app.mount("/sub", sub_app)
    assert find_unguarded_service_routes(app) == ["DELETE /sub/purge", "PUT /nested", "WEBSOCKET /ws"]


# --- Fix round 1 (W074-SEC-1): the D-03 grant check on its own ---
# Every token below is minted inside OBO_TOKEN_TTL_SECONDS, so the TTL check cannot be what
# refuses it: only the service:act_for_user grant (resolved receiver-side) stands in the way.

_SERVICES_WITHOUT_ACT_FOR_USER = sorted(
    identity.value for identity, granted in SERVICE_PERMISSIONS.items()
    if ServicePermission.ACT_FOR_USER not in granted)


@pytest.mark.asyncio
@pytest.mark.parametrize("service_name", _SERVICES_WITHOUT_ACT_FOR_USER)
async def test_in_ttl_obo_from_a_service_without_act_for_user_is_rejected_by_both_dependencies(
        manager, service_name):
    reset_current_user_id()
    victim = str(uuid4())
    # Control: the same token shape from the orchestrator passes every other obo check.
    control = manager.create_service_token(
        "orchestrator-service", expire_minutes=5, extra_metadata={"obo_sub": victim})
    assert (await mw.get_current_user(_Req(), _creds(control))).user_id == victim
    reset_current_user_id()

    token = manager.create_service_token(service_name, expire_minutes=5, extra_metadata={"obo_sub": victim})
    for dependency in (mw.get_current_user, mw.get_current_service):
        with pytest.raises(HTTPException) as exc:
            await dependency(_Req(), _creds(token))
        assert exc.value.status_code == 401
        assert exc.value.detail in _OBO_REJECTION_DETAILS
        assert get_current_user_id() is None


@pytest.mark.asyncio
async def test_get_current_user_rejects_in_ttl_obo_from_an_unknown_service_identity(manager):
    reset_current_user_id()
    token = _signed(sub="service:config-service",
                    metadata={"service_name": "config-service", "obo_sub": str(uuid4())})
    with pytest.raises(HTTPException) as exc:
        await mw.get_current_user(_Req(), _creds(token))
    assert exc.value.status_code == 401
    assert get_current_user_id() is None
