"""MVP-344 (supporting; WS-08 closes it): CLINICIAN/ADMIN tokens without mfa=true are refused (D-08)."""
from __future__ import annotations

import time
from uuid import uuid4

import jwt
import pytest
from fastapi import Depends, FastAPI, HTTPException
from fastapi.testclient import TestClient
from pydantic import ValidationError
from structlog.testing import capture_logs

from solace_security import middleware as mw
from solace_security.auth import AuthSettings, InMemoryTokenBlacklist, JWTManager, TokenType
from solace_security.middleware import (
    AuthenticatedUser,
    authorize_subject,
    can_access_subject,
    get_current_user,
    require_mfa_for_roles,
    require_roles,
)
from solace_security.service_auth import ServiceAuthSettings, ServiceTokenManager

SECRET = "test-secret-key-32-bytes-long!!!"
MFA_REQUIRED = {"detail": {"code": "MFA_REQUIRED",
                           "message": "Multi-factor authentication is required for this account"}}
NOT_TRUE = [False, None, 1, "true"]
# Signed claims that a lax boolean field reads as True.
COERCED = [1, 1.0, "1", "true", "True", "t", "yes", "y", "on"]


def _token(roles, mfa) -> str:
    now = int(time.time())
    return jwt.encode({"sub": str(uuid4()), "type": "access", "jti": str(uuid4()), "iat": now, "exp": now + 600,
                       "iss": "solace-ai", "aud": "solace-ai-api", "roles": roles, "mfa": mfa,
                       "amr": ["pwd", "otp"] if mfa else ["pwd"]}, SECRET, algorithm="HS256")


def _principal(*roles, mfa) -> AuthenticatedUser:
    """``model_copy`` validates nothing, so ``mfa`` can also be a value that is only truthy."""
    user = AuthenticatedUser(user_id=str(uuid4()), token_type=TokenType.ACCESS, roles=list(roles))
    return user.model_copy(update={"mfa": mfa})


@pytest.fixture
def client(monkeypatch):
    manager = JWTManager(AuthSettings(secret_key=SECRET), token_blacklist=InMemoryTokenBlacklist())
    monkeypatch.setattr(mw, "_get_jwt_manager", lambda: manager)
    app = FastAPI()

    @app.get("/phi")
    async def phi(user: AuthenticatedUser = Depends(require_mfa_for_roles("clinician", "admin"))):
        return {"user": user.user_id}

    @app.get("/subject/{subject_id}")
    async def subject(subject_id: str, user: AuthenticatedUser = Depends(get_current_user)):
        return {"allowed": await can_access_subject(user, subject_id, checker=_AssignedChecker()), "mfa": user.mfa,
                "admin": user.has_role_with_mfa("admin")}

    return TestClient(app)


@pytest.mark.parametrize("roles,mfa,status", [
    (["clinician"], False, 403), (["admin"], False, 403), (["user", "clinician"], False, 403),
    (["clinician"], True, 200), (["admin"], True, 200), (["user"], False, 200), ([], False, 200)])
def test_mfa_is_required_for_privileged_roles(client, roles, mfa, status):
    response = client.get("/phi", headers={"Authorization": f"Bearer {_token(roles, mfa)}"})
    assert response.status_code == status
    if status == 403:
        assert response.json() == MFA_REQUIRED


@pytest.mark.parametrize("claim,status", [*[(value, 403) for value in COERCED],
                                          (False, 403), (0, 403), ("false", 403), (None, 401), (2, 401), ("", 401)])
def test_a_signed_claim_that_is_not_the_value_true_is_refused(client, claim, status):
    token = _token(["admin"], claim)
    response = client.get("/phi", headers={"Authorization": f"Bearer {token}"})
    assert response.status_code == status
    if status == 403:
        assert response.json() == MFA_REQUIRED


@pytest.mark.parametrize("claim", COERCED)
def test_a_signed_claim_that_is_only_truthy_is_no_second_factor_in_a_handler(client, claim):
    headers = {"Authorization": f"Bearer {_token(['clinician', 'admin'], claim)}"}
    response = client.get(f"/subject/{uuid4()}", headers=headers)
    assert (response.status_code, response.json()) == (200, {"allowed": False, "mfa": False, "admin": False})


def test_the_signed_claim_true_is_a_second_factor_in_a_handler(client):
    headers = {"Authorization": f"Bearer {_token(['clinician', 'admin'], True)}"}
    assert client.get(f"/subject/{uuid4()}", headers=headers).json() == {"allowed": True, "mfa": True, "admin": True}


@pytest.mark.parametrize("claim", COERCED)
def test_a_principal_is_not_built_with_a_value_that_is_only_truthy(claim):
    with pytest.raises(ValidationError):
        AuthenticatedUser(user_id=str(uuid4()), token_type=TokenType.ACCESS, roles=["admin"], mfa=claim)


def test_obo_principal_is_not_blocked(client):
    manager = ServiceTokenManager(AuthSettings(secret_key=SECRET),
                                  ServiceAuthSettings(service_name="orchestrator-service"))
    obo = manager.create_service_token("orchestrator-service", on_behalf_of=str(uuid4())).token
    assert client.get("/phi", headers={"Authorization": f"Bearer {obo}"}).status_code == 200


def test_without_a_token_the_answer_is_401(client):
    assert client.get("/phi").status_code == 401


@pytest.mark.asyncio
@pytest.mark.parametrize("mfa", NOT_TRUE)
async def test_only_the_value_true_counts_and_a_refusal_is_logged_with_ids_only(mfa):
    user = _principal("admin", mfa=mfa)
    with capture_logs() as logs, pytest.raises(HTTPException) as exc:
        await require_mfa_for_roles("admin")(user)
    assert (exc.value.status_code, {"detail": exc.value.detail}) == (403, MFA_REQUIRED)
    assert logs == [{"event": "mfa_required", "log_level": "warning", "user_id": user.user_id,
                     "mfa_roles": ("admin",)}]


def test_a_guard_without_a_role_is_refused():
    with pytest.raises(ValueError):
        require_mfa_for_roles()


def test_the_guards_name_their_roles_for_the_route_check():
    """WS-07.9 finds a staff route without MFA by these two markers."""
    role_guard, mfa_guard = require_roles("admin", "superadmin"), require_mfa_for_roles("clinician", "admin")
    assert role_guard.__solace_roles__ == ("admin", "superadmin")
    assert mfa_guard.__solace_mfa_roles__ == ("clinician", "admin")
    assert not hasattr(role_guard, "__solace_mfa_roles__") and not hasattr(mfa_guard, "__solace_roles__")


@pytest.mark.parametrize("held,asked,mfa,answer", [
    (["admin"], ["admin"], True, True), (["user", "superadmin"], ["admin", "superadmin"], True, True),
    (["clinician"], ["admin"], True, False), (["user"], ["admin"], True, False), (["admin"], [], True, False),
    *[(["admin"], ["admin"], mfa, False) for mfa in NOT_TRUE]])
def test_has_role_with_mfa_needs_the_role_and_the_factor(held, asked, mfa, answer):
    assert _principal(*held, mfa=mfa).has_role_with_mfa(*asked) is answer


class _AssignedChecker:
    def __init__(self):
        self.asked = 0

    async def is_assigned(self, clinician_id, subject_user_id):
        self.asked += 1
        return True

    async def acknowledged_recent_episode(self, clinician_id, subject_user_id, *, within_hours=72):
        self.asked += 1
        return True


@pytest.mark.asyncio
async def test_assigned_clinician_without_mfa_cannot_reach_the_subject():
    clinician = AuthenticatedUser(user_id=str(uuid4()), token_type=TokenType.ACCESS, roles=["clinician"], mfa=False)
    assert await can_access_subject(clinician, uuid4(), checker=_AssignedChecker()) is False
    verified = clinician.model_copy(update={"mfa": True})
    assert await can_access_subject(verified, uuid4(), checker=_AssignedChecker()) is True


@pytest.mark.asyncio
@pytest.mark.parametrize("mfa", NOT_TRUE)
async def test_a_clinician_without_mfa_is_refused_before_the_lookup(mfa):
    clinician, patient, checker = _principal("clinician", mfa=mfa), str(uuid4()), _AssignedChecker()
    with capture_logs() as logs, pytest.raises(HTTPException) as exc:
        await authorize_subject(clinician, patient, checker=checker)
    assert (exc.value.status_code, exc.value.detail["code"]) == (403, "SUBJECT_FORBIDDEN")
    assert checker.asked == 0
    assert logs == [{"event": "subject_access_denied", "log_level": "warning", "user_id": clinician.user_id,
                     "subject_user_id": patient, "reason": "mfa"}]


@pytest.mark.asyncio
@pytest.mark.parametrize("role", ["user", "clinician", "admin"])
async def test_nobody_needs_mfa_for_their_own_data(role):
    user, checker = _principal(role, mfa=False), _AssignedChecker()
    assert await can_access_subject(user, user.user_id, checker=checker) is True
    assert checker.asked == 0
