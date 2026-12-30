"""MVP-103 (W4): the admin roster and erasure endpoints refuse an admin token without MFA."""
from __future__ import annotations

import time
from types import SimpleNamespace
from uuid import uuid4

import jwt
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from solace_security import middleware as mw
from solace_security.auth import AuthSettings, InMemoryTokenBlacklist, JWTManager
from src.api import router as api_router
from src.domain.service import UserService
from fixtures import InMemoryErasureRequestRepository, InMemoryUserPreferencesRepository, InMemoryUserRepository

SECRET = "test-secret-key-32-bytes-long!!!"
CLIN, PAT, REQ = uuid4(), uuid4(), uuid4()
# The last column is the answer to an admin with MFA: nobody of these exists, and nobody is on call.
ROUTES = [("PUT", f"/api/v1/admin/clinicians/{CLIN}/on-call", {"on_call": True, "backup": False}, 404),
          ("POST", "/api/v1/admin/assignments", {"clinician_id": str(CLIN), "user_id": str(PAT)}, 404),
          ("DELETE", f"/api/v1/admin/assignments?clinician_id={CLIN}&user_id={PAT}", None, 404),
          ("GET", f"/api/v1/admin/assignments?clinician_id={CLIN}", None, 200),
          ("GET", f"/api/v1/admin/erasure-requests/{REQ}", None, 404),
          ("GET", "/api/v1/users/on-call-clinicians", None, 200),
          ("PUT", f"/api/v1/users/{CLIN}/on-call", {"is_on_call": True}, 404)]
IDS = ["on-call-and-backup", "assignment", "end-of-assignment", "assignments", "erasure-request", "on-call-list", "on-call"]


def _token(mfa: object, role: str = "admin") -> dict[str, str]:
    now = int(time.time())
    token = jwt.encode({"sub": str(uuid4()), "type": "access", "jti": str(uuid4()), "iat": now, "exp": now + 600,
                        "iss": "solace-ai", "aud": "solace-ai-api", "roles": [role], "mfa": mfa,
                        "amr": ["pwd", "otp"] if mfa else ["pwd"]}, SECRET, algorithm="HS256")
    return {"Authorization": f"Bearer {token}"}


@pytest.fixture
def client(monkeypatch):
    manager = JWTManager(AuthSettings(secret_key=SECRET), token_blacklist=InMemoryTokenBlacklist())
    monkeypatch.setattr(mw, "_get_jwt_manager", lambda: manager)
    app = FastAPI()
    app.include_router(api_router, prefix="/api/v1")
    app.state.service = SimpleNamespace(user_service=UserService(
        user_repository=InMemoryUserRepository(), preferences_repository=InMemoryUserPreferencesRepository(),
        erasure_request_repository=InMemoryErasureRequestRepository()))
    return TestClient(app)


@pytest.mark.parametrize("method,path,body,answer", ROUTES, ids=IDS)
def test_mvp_103_admin_routes_require_mfa(client, method, path, body, answer) -> None:
    denied = client.request(method, path, json=body, headers=_token(False))
    assert denied.status_code == 403 and denied.json()["detail"]["code"] == "MFA_REQUIRED"
    assert client.request(method, path, json=body, headers=_token(True)).status_code == answer


@pytest.mark.parametrize("role", ["user", "clinician"])
@pytest.mark.parametrize("method,path,body,answer", ROUTES, ids=IDS)
def test_mvp_103_a_second_factor_does_not_replace_the_admin_role(client, method, path, body, answer, role) -> None:
    for mfa in (False, True):
        denied = client.request(method, path, json=body, headers=_token(mfa, role))
        assert denied.status_code == 403 and "MFA_REQUIRED" not in denied.text


def _dependencies(dependant) -> list:
    return [dependant.call, *(call for child in dependant.dependencies for call in _dependencies(child))]


def test_mvp_103_every_route_for_admins_carries_the_mfa_guard() -> None:
    """Also a route that somebody adds later: ``require_roles`` alone lets a stolen password in."""
    guarded = {}
    for route in api_router.routes:
        calls = _dependencies(route.dependant)
        roles = {role for call in calls for role in getattr(call, "__solace_roles__", ())}
        if roles:
            guarded[route.path] = roles <= {role for call in calls for role in getattr(call, "__solace_mfa_roles__", ())}
    assert guarded == dict.fromkeys(("/admin/clinicians/{user_id}/on-call", "/admin/assignments", "/users/{user_id}/on-call",
                                     "/admin/erasure-requests/{request_id}", "/users/on-call-clinicians"), True)
