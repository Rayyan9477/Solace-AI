"""MVP-103 / MVP-105: the roster is service-only, the care team honours crisis-contact consent, admins manage on-call."""
from __future__ import annotations

import asyncio
import time
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace
from uuid import uuid4

import jwt
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from fixtures import (
    InMemoryConsentRepository,
    InMemoryUserPreferencesRepository,
    InMemoryUserRepository,
)

from solace_common.request_context import get_current_user_id
from solace_security import middleware as mw
from solace_security.auth import AuthSettings, InMemoryTokenBlacklist, JWTManager
from solace_security.middleware import find_unguarded_service_routes
from solace_security.service_auth import ServiceAuthSettings, ServiceTokenManager
from src.api import router as api_router
from src.api_deps import get_user_service
from src.domain.entities import User
from src.domain.service import UpdateUserResult, UserService
from src.domain.value_objects import AccountStatus, ConsentRecord, ConsentType, UserRole
from src.internal_api import internal_router

SECRET = "test-secret-key-32-bytes-long!!!"


def _user_token(roles: list[str]) -> str:
    now = int(time.time())
    return jwt.encode({"sub": str(uuid4()), "type": "access", "jti": str(uuid4()), "iat": now, "exp": now + 600,
                       "iss": "solace-ai", "aud": "solace-ai-api", "roles": roles, "mfa": True,
                       "amr": ["pwd", "otp"]}, SECRET, algorithm="HS256")


def _service_token(service: str) -> str:
    manager = ServiceTokenManager(AuthSettings(secret_key=SECRET), ServiceAuthSettings(service_name=service))
    return manager.create_service_token(service).token


@pytest.fixture
def world(monkeypatch):
    manager = JWTManager(AuthSettings(secret_key=SECRET), token_blacklist=InMemoryTokenBlacklist())
    monkeypatch.setattr(mw, "_get_jwt_manager", lambda: manager)
    users, consents = InMemoryUserRepository(), InMemoryConsentRepository()
    svc = UserService(user_repository=users, preferences_repository=InMemoryUserPreferencesRepository(),
                      consent_repository=consents)
    app = FastAPI()
    app.include_router(api_router, prefix="/api/v1")
    app.include_router(internal_router, prefix="/api/v1/internal")
    app.state.service = SimpleNamespace(user_service=svc, user_repository=users)
    return SimpleNamespace(app=app, client=TestClient(app), users=users, consents=consents, svc=svc)


async def _clinician(users, *, on_call=True) -> User:
    return await users.save(User(email=f"clin-{uuid4().hex[:6]}@test.invalid", password_hash="x", display_name="Dr On",
                                 role=UserRole.CLINICIAN, status=AccountStatus.ACTIVE, is_on_call=on_call,
                                 phone_number="+15555550100", email_verified=True))


async def test_mvp_103_roster_is_service_only_and_permission_checked(world) -> None:
    clinician = await _clinician(world.users)
    ok = world.client.get("/api/v1/internal/clinicians/on-call",
                          headers={"Authorization": f"Bearer {_service_token('notification-service')}"})
    assert ok.status_code == 200
    assert ok.json() == {"clinicians": [{"user_id": str(clinician.user_id), "display_name": "Dr On",
                                         "email": clinician.email, "phone_e164": "+15555550100",
                                         "role": "clinician", "is_backup": False}]}
    other = world.client.get("/api/v1/internal/clinicians/on-call",
                             headers={"Authorization": f"Bearer {_service_token('memory-service')}"})
    assert other.status_code == 403
    user = world.client.get("/api/v1/internal/clinicians/on-call",
                            headers={"Authorization": f"Bearer {_user_token(['user'])}"})
    assert user.status_code in (401, 403) and "clinicians" not in user.text
    assert find_unguarded_service_routes(world.app) == []


async def test_mvp_103_care_team_contact_fields_need_crisis_contact_consent(world) -> None:
    clinician = await _clinician(world.users)
    patient = await world.users.save(User(email="pat@test.invalid", password_hash="x", display_name="Pat",
                                          status=AccountStatus.ACTIVE, phone_number="+15555550199"))
    await world.users.assign_patient_to_clinician(clinician.user_id, patient.user_id)
    headers = {"Authorization": f"Bearer {_service_token('notification-service')}"}
    url = f"/api/v1/internal/users/{patient.user_id}/care-team"
    hidden = world.client.get(url, headers=headers).json()
    assert (hidden["crisis_contact_consent"], hidden["display_name"], hidden["contact_email"],
            hidden["contact_phone_e164"]) == (False, None, None, None)
    assert [c["user_id"] for c in hidden["clinicians"]] == [str(clinician.user_id)]
    await world.consents.save(ConsentRecord(consent_id=uuid4(), user_id=patient.user_id,
                                            consent_type=ConsentType.CRISIS_CONTACT, granted=True, version="1.0"))
    shown = world.client.get(url, headers=headers).json()
    assert (shown["crisis_contact_consent"], shown["display_name"], shown["contact_email"],
            shown["contact_phone_e164"]) == (True, "Pat", "pat@test.invalid", "+15555550199")
    assert world.client.get(f"/api/v1/internal/users/{uuid4()}/care-team", headers=headers).status_code == 404


async def test_mvp_103_public_on_call_routes_are_admin_only(world) -> None:
    clinician = await _clinician(world.users, on_call=False)
    user = {"Authorization": f"Bearer {_user_token(['user'])}"}
    admin = {"Authorization": f"Bearer {_user_token(['admin'])}"}
    assert world.client.get("/api/v1/users/on-call-clinicians", headers=user).status_code == 403
    assert world.client.get("/api/v1/users/on-call-clinicians", headers=admin).status_code == 200
    assert world.client.put(f"/api/v1/users/{clinician.user_id}/on-call", json={"is_on_call": True},
                            headers=user).status_code == 403


async def test_mvp_105_admin_sets_on_call_backup_and_assignments(world) -> None:
    clinician = await _clinician(world.users, on_call=False)
    patient = await world.users.save(User(email="p2@test.invalid", password_hash="x", display_name="P2"))
    admin = {"Authorization": f"Bearer {_user_token(['admin'])}"}
    r = world.client.put(f"/api/v1/admin/clinicians/{clinician.user_id}/on-call",
                         json={"on_call": True, "backup": True}, headers=admin)
    assert r.status_code == 204
    roster = await world.svc.get_on_call_roster()
    assert [(c.user_id, c.is_backup) for c in roster] == [(clinician.user_id, True)]
    r = world.client.post("/api/v1/admin/assignments",
                          json={"clinician_id": str(clinician.user_id), "user_id": str(patient.user_id)}, headers=admin)
    assert r.status_code == 201
    assert await world.users.is_patient_assigned_to_clinician(clinician.user_id, patient.user_id)
    not_clinician = world.client.put(f"/api/v1/admin/clinicians/{patient.user_id}/on-call",
                                     json={"on_call": True, "backup": False}, headers=admin)
    assert not_clinician.status_code == 400
    user = {"Authorization": f"Bearer {_user_token(['user'])}"}
    assert world.client.post("/api/v1/admin/assignments", json={"clinician_id": str(clinician.user_id),
                             "user_id": str(patient.user_id)}, headers=user).status_code == 403


async def test_ws04_f6_the_list_of_the_admin_says_who_is_backup(world, monkeypatch) -> None:
    """Both runbooks have the operator read this list after a change, and the minimum is a primary and a backup."""
    backup, primary = await _clinician(world.users), await _clinician(world.users)
    admin = {"Authorization": f"Bearer {_user_token(['admin'])}"}
    assert world.client.put(f"/api/v1/admin/clinicians/{backup.user_id}/on-call", json={"on_call": True, "backup": True},
                            headers=admin).status_code == 204
    answer = world.client.get("/api/v1/users/on-call-clinicians", headers=admin).json()
    assert answer == {"count": 2, "clinicians": [
        {"user_id": str(who.user_id), "display_name": "Dr On", "email": who.email, "phone_number": "+15555550100", "backup": is_backup}
        for who, is_backup in ((primary, False), (backup, True))]}

    async def _down() -> list:
        raise RuntimeError("synthetic: the database is gone")

    monkeypatch.setattr(world.users, "list_on_call_roster", _down)      # an empty list would mean that nobody is on call
    failed = TestClient(world.app, raise_server_exceptions=False).get("/api/v1/users/on-call-clinicians", headers=admin)
    assert failed.status_code == 500 and "clinicians" not in failed.text


# --- Beyond the brief's block: W1 readiness addenda (an outage never reads as "nobody is on call") ---


def _notification() -> dict[str, str]:
    return {"Authorization": f"Bearer {_service_token('notification-service')}"}


def _admin() -> dict[str, str]:
    return {"Authorization": f"Bearer {_user_token(['admin'])}"}


async def _patient(users, **fields) -> User:
    return await users.save(User(email=f"pat-{uuid4().hex[:6]}@test.invalid", password_hash="x", display_name="Pat",
                                 status=AccountStatus.ACTIVE, phone_number="+15555550199", **fields))


async def _consent(consents, user_id, granted: bool, at: datetime | None = None) -> None:
    await consents.save(ConsentRecord(consent_id=uuid4(), user_id=user_id, consent_type=ConsentType.CRISIS_CONTACT,
                                      granted=granted, version="1.0", granted_at=at or datetime.now(UTC)))


async def test_mvp_103_unknown_or_deleted_patient_is_a_404_with_the_code_at_the_top_level(world) -> None:
    gone = await _patient(world.users)
    gone.soft_delete()
    for user_id in (uuid4(), gone.user_id):
        response = world.client.get(f"/api/v1/internal/users/{user_id}/care-team", headers=_notification())
        assert (response.status_code, response.json()) == (404, {"code": "USER_NOT_FOUND"})


async def test_mvp_103_care_team_route_is_service_only_and_permission_checked(world) -> None:
    patient = await _patient(world.users)
    url = f"/api/v1/internal/users/{patient.user_id}/care-team"
    assert world.client.get(url).status_code == 401
    assert world.client.get(url, headers=_admin()).status_code == 401
    memory = {"Authorization": f"Bearer {_service_token('memory-service')}"}
    assert world.client.get(url, headers=memory).status_code == 403


async def test_mvp_103_a_roster_or_care_team_outage_is_a_5xx_not_an_empty_list(world, monkeypatch) -> None:
    patient = await _patient(world.users)

    async def _down(*args, **kwargs):
        raise ConnectionError("database down")

    monkeypatch.setattr(world.users, "list_on_call_roster", _down)
    monkeypatch.setattr(world.users, "list_care_team", _down)
    client = TestClient(world.app, raise_server_exceptions=False)
    for path in ("/clinicians/on-call", f"/users/{patient.user_id}/care-team"):
        assert client.get(f"/api/v1/internal{path}", headers=_notification()).status_code == 500


async def test_mvp_103_a_failed_consent_read_hides_contact_details_and_keeps_the_clinicians(world, monkeypatch) -> None:
    clinician, patient = await _clinician(world.users), await _patient(world.users)
    await world.users.assign_patient_to_clinician(clinician.user_id, patient.user_id)
    await _consent(world.consents, patient.user_id, True)

    async def _down(*args, **kwargs):
        raise ConnectionError("database down")

    monkeypatch.setattr(world.consents, "has_active_consent", _down)
    team = await world.svc.get_care_team(patient.user_id)
    assert (team.crisis_contact_consent, team.display_name, team.contact_email, team.contact_phone_e164) == (
        False, None, None, None)
    assert [c.user_id for c in team.clinicians] == [clinician.user_id]


async def test_mvp_103_the_latest_crisis_contact_decision_wins_and_is_read_as_the_patient(world, monkeypatch) -> None:
    patient, now = await _patient(world.users), datetime.now(UTC)
    await _consent(world.consents, patient.user_id, True, now - timedelta(days=2))
    assert (await world.svc.get_care_team(patient.user_id)).contact_email == patient.email
    await _consent(world.consents, patient.user_id, False, now - timedelta(days=1))
    real, seen = world.consents.has_active_consent, []

    async def _recording(user_id, consent_type):
        seen.append((get_current_user_id(), consent_type))
        return await real(user_id, consent_type)

    monkeypatch.setattr(world.consents, "has_active_consent", _recording)
    revoked = await world.svc.get_care_team(patient.user_id)
    assert (revoked.crisis_contact_consent, revoked.contact_email) == (False, None)
    assert seen == [(str(patient.user_id), ConsentType.CRISIS_CONTACT)]
    assert get_current_user_id() is None


async def test_mvp_103_a_grant_and_a_revocation_at_the_same_instant_count_as_revoked(world) -> None:
    patient, now = await _patient(world.users), datetime.now(UTC)
    await _consent(world.consents, patient.user_id, False, now)
    await _consent(world.consents, patient.user_id, True, now)
    assert (await world.svc.get_care_team(patient.user_id)).crisis_contact_consent is False


async def test_mvp_103_care_team_never_lists_a_clinician_who_is_not_active(world) -> None:
    patient, active, suspended = (await _patient(world.users), await _clinician(world.users, on_call=False),
                                  await _clinician(world.users))
    for clinician in (active, suspended):
        await world.users.assign_patient_to_clinician(clinician.user_id, patient.user_id)
    suspended.status = AccountStatus.SUSPENDED
    assert [c.user_id for c in (await world.svc.get_care_team(patient.user_id)).clinicians] == [active.user_id]
    assert await world.svc.get_on_call_roster() == []


async def test_mvp_105_primaries_come_first_and_leaving_on_call_clears_the_backup_flag(world) -> None:
    backup, primary = await _clinician(world.users), await _clinician(world.users)
    await world.svc.set_on_call_status(backup.user_id, True, backup=True)
    assert [c.user_id for c in await world.svc.get_on_call_roster()] == [primary.user_id, backup.user_id]
    url = f"/api/v1/admin/clinicians/{backup.user_id}/on-call"
    assert world.client.put(url, json={"on_call": False, "backup": True}, headers=_admin()).status_code == 204
    assert [c.user_id for c in await world.svc.get_on_call_roster()] == [primary.user_id]
    assert (await world.svc.set_on_call_status(backup.user_id, True)).user.is_on_call is True
    assert [c.is_backup for c in await world.svc.get_on_call_roster()] == [False, False]


async def test_mvp_105_admin_routes_answer_with_a_code_and_refuse_everyone_but_an_admin(world) -> None:
    clinician, patient = await _clinician(world.users), await _patient(world.users)
    on_call, assign = f"/api/v1/admin/clinicians/{clinician.user_id}/on-call", "/api/v1/admin/assignments"
    flags = {"on_call": False, "backup": False}
    pair = {"clinician_id": str(clinician.user_id), "user_id": str(patient.user_id)}
    for roles in (["user"], ["clinician"]):
        headers = {"Authorization": f"Bearer {_user_token(roles)}"}
        assert world.client.put(on_call, json=flags, headers=headers).status_code == 403
        assert world.client.put(f"/api/v1/users/{clinician.user_id}/on-call", json={"is_on_call": False},
                                headers=headers).status_code == 403
        assert world.client.post(assign, json=pair, headers=headers).status_code == 403
    assert (await world.users.get_by_id(clinician.user_id)).is_on_call is True
    assert world.client.put(on_call, json={"on_call": True}, headers=_admin()).status_code == 422
    unknown = world.client.put(f"/api/v1/admin/clinicians/{uuid4()}/on-call", json=flags, headers=_admin())
    assert (unknown.status_code, unknown.json()["detail"]["code"]) == (404, "USER_NOT_FOUND")
    patient_flags = world.client.put(f"/api/v1/admin/clinicians/{patient.user_id}/on-call", json=flags, headers=_admin())
    assert (patient_flags.status_code, patient_flags.json()["detail"]["code"]) == (400, "INVALID_ROLE")
    created = world.client.post(assign, json=pair, headers=_admin())
    assert (created.status_code, created.json()) == (201, pair)
    for bad in ({**pair, "clinician_id": str(uuid4())}, {**pair, "user_id": str(uuid4())},
                {**pair, "clinician_id": str(patient.user_id)}):
        missing = world.client.post(assign, json=bad, headers=_admin())
        assert (missing.status_code, missing.json()["detail"]["code"]) == (404, "NOT_FOUND")


# --- Fix round 1 ---


async def test_mvp_103_a_consent_read_that_hangs_does_not_hold_back_the_clinicians(world, monkeypatch) -> None:
    """The pager gives up on the whole lookup after 3 s, so a stalled consent read must lose only the details."""
    clinician, patient = await _clinician(world.users), await _patient(world.users)
    await world.users.assign_patient_to_clinician(clinician.user_id, patient.user_id)
    await _consent(world.consents, patient.user_id, True)

    async def _hang(*args, **kwargs):
        await asyncio.sleep(60)

    monkeypatch.setattr(world.consents, "has_active_consent", _hang)
    team = await asyncio.wait_for(world.svc.get_care_team(patient.user_id), timeout=2.0)
    assert (team.crisis_contact_consent, team.display_name, team.contact_email, team.contact_phone_e164) == (
        False, None, None, None)
    assert [c.user_id for c in team.clinicians] == [clinician.user_id]
    assert get_current_user_id() is None


@pytest.mark.parametrize("status", [s for s in AccountStatus if s is not AccountStatus.ACTIVE])
async def test_mvp_105_an_admin_is_told_when_a_clinician_who_is_not_active_cannot_cover(world, status) -> None:
    """The pager skips such a clinician, so a 2xx would promise cover that does not exist."""
    clinician, patient = await _clinician(world.users, on_call=False), await _patient(world.users)
    clinician.status = status
    refused = {"code": "CLINICIAN_NOT_ACTIVE", "message": "The clinician's account is not active"}
    on_call = f"/api/v1/admin/clinicians/{clinician.user_id}/on-call"
    pair = {"clinician_id": str(clinician.user_id), "user_id": str(patient.user_id)}
    for response in (
        world.client.put(on_call, json={"on_call": True, "backup": False}, headers=_admin()),
        world.client.put(on_call, json={"on_call": True, "backup": True}, headers=_admin()),
        world.client.put(f"/api/v1/users/{clinician.user_id}/on-call", json={"is_on_call": True}, headers=_admin()),
        world.client.post("/api/v1/admin/assignments", json=pair, headers=_admin()),
    ):
        assert (response.status_code, response.json()) == (400, {"detail": refused})
    assert (await world.users.get_by_id(clinician.user_id)).is_on_call is False
    assert not await world.users.is_patient_assigned_to_clinician(clinician.user_id, patient.user_id)


async def test_mvp_105_a_suspended_clinician_can_still_be_taken_off_call(world) -> None:
    clinician = await _clinician(world.users)
    clinician.status = AccountStatus.SUSPENDED
    response = world.client.put(f"/api/v1/admin/clinicians/{clinician.user_id}/on-call",
                                json={"on_call": False, "backup": False}, headers=_admin())
    assert response.status_code == 204
    assert (await world.users.get_by_id(clinician.user_id)).is_on_call is False


@pytest.mark.parametrize(("method", "path", "body", "op", "expected"), [
    ("PUT", "/users/{uid}/on-call", {"is_on_call": True}, "set_on_call_status",
     {"USER_NOT_FOUND": (404, "User not found"), "INVALID_ROLE": (400, "Only clinicians can be set on-call"),
      "UPDATE_FAILED": (500, "On-call update failed")}),
    ("PUT", "/admin/clinicians/{uid}/on-call", {"on_call": True, "backup": False}, "set_on_call_status",
     {"USER_NOT_FOUND": (404, "User not found"), "INVALID_ROLE": (400, "Only clinicians can be set on-call"),
      "UPDATE_FAILED": (500, "On-call update failed")}),
    ("POST", "/admin/assignments", {"clinician_id": str(uuid4()), "user_id": str(uuid4())}, "assign_patient",
     {"NOT_FOUND": (404, "Clinician or patient not found"), "FORBIDDEN": (500, "Assignment failed")}),
])
def test_mvp_327_admin_routes_answer_with_a_code_and_a_fixed_message(world, method, path, body, op, expected) -> None:
    """MVP-327 on the admin-only routes: a result that carried exception text would not reach the client."""
    for code, (status, message) in expected.items():
        async def _fail(*args, _code=code, **kwargs):
            return UpdateUserResult(error="connection to db-internal:5432 failed", error_code=_code)

        world.app.dependency_overrides[get_user_service] = lambda fail=_fail: SimpleNamespace(**{op: fail})
        response = world.client.request(method, f"/api/v1{path.format(uid=uuid4())}", json=body, headers=_admin())
        assert (response.status_code, response.json()) == (status, {"detail": {"code": code, "message": message}})
