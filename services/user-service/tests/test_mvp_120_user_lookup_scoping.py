"""Supports MVP-120: only the user or an assigned clinician can read a user by id; admins and other users cannot."""
from __future__ import annotations

from types import SimpleNamespace
from uuid import uuid4

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from fixtures import InMemoryUserPreferencesRepository, InMemoryUserRepository

from solace_common.request_context import get_current_user_id
from solace_security import middleware as mw
from solace_security.audit import AuditEventType, AuditOutcome
from solace_security.auth import AuthSettings, InMemoryTokenBlacklist, JWTManager
from solace_security.service_auth import ServiceAuthSettings, ServiceTokenManager
from src.api import router as api_router
from src.domain.entities import User
from src.domain.service import UserService
from src.infrastructure.jwt_service import JWTConfig, JWTService

SECRET = "test-secret-key-32-bytes-long!!!"


def _token(sub, role: str, *, mfa: bool | None = None) -> dict[str, str]:
    """An access token as this service issues it at login: staff have the second factor unless ``mfa`` is False (D-08)."""
    pair = JWTService(JWTConfig(secret_key=SECRET)).generate_token_pair(
        sub, "caller@test.invalid", role, mfa=role != "user" if mfa is None else mfa)
    return {"Authorization": f"Bearer {pair.access_token}"}


class _Checker:
    def __init__(self, assigned) -> None:
        self.assigned, self.acknowledged, self.error = assigned, {}, None

    async def is_assigned(self, clinician_id, subject_user_id) -> bool:
        if self.error is not None:
            raise self.error
        return (clinician_id, subject_user_id) in self.assigned

    async def acknowledged_recent_episode(self, clinician_id, subject_user_id, *, within_hours=72) -> bool:
        """``acknowledged`` holds how many hours ago each episode was acknowledged."""
        hours_ago = self.acknowledged.get((clinician_id, subject_user_id))
        return hours_ago is not None and hours_ago <= within_hours


@pytest.fixture
async def world(monkeypatch):
    manager = JWTManager(AuthSettings(secret_key=SECRET), token_blacklist=InMemoryTokenBlacklist())
    monkeypatch.setattr(mw, "_get_jwt_manager", lambda: manager)
    audits: list = []

    async def _audit(event_type, **kwargs) -> None:
        audits.append((event_type, kwargs))

    monkeypatch.setattr("solace_security.audit_runtime.audit", _audit)
    users, reads = InMemoryUserRepository(), []
    patient = User(email="pat@test.invalid", password_hash="x", display_name="Pat")
    await users.save(patient)
    get_by_id = users.get_by_id

    async def _recording(user_id):
        reads.append((str(user_id), get_current_user_id()))
        return await get_by_id(user_id)

    monkeypatch.setattr(users, "get_by_id", _recording)
    assigned, stranger = uuid4(), uuid4()
    checker = _Checker({(str(assigned), str(patient.user_id))})
    app = FastAPI()
    app.include_router(api_router, prefix="/api/v1")
    app.state.service = SimpleNamespace(
        user_service=UserService(user_repository=users, preferences_repository=InMemoryUserPreferencesRepository()),
        jwt_service=JWTService(JWTConfig(secret_key=SECRET)), subject_checker=checker)
    return SimpleNamespace(client=TestClient(app, raise_server_exceptions=False), app=app, patient=patient, reads=reads,
                           assigned=assigned, stranger=stranger, checker=checker, audits=audits)


def _get(world, user_id, headers):
    return world.client.get(f"/api/v1/users/{user_id}", headers=headers)


@pytest.mark.parametrize("who,role,status", [("self", "user", 200), ("assigned", "clinician", 200),
                                              ("stranger", "clinician", 403), ("stranger", "admin", 403),
                                              ("stranger", "system", 403), ("assigned", "admin", 403),
                                              ("stranger", "user", 403)])
def test_mvp_120_user_lookup_is_subject_scoped(world, who, role, status) -> None:
    sub = {"self": world.patient.user_id, "assigned": world.assigned, "stranger": world.stranger}[who]
    response = _get(world, world.patient.user_id, _token(sub, role))
    assert response.status_code == status
    if status == 403:
        assert response.json()["detail"]["code"] == "SUBJECT_FORBIDDEN" and "pat@" not in response.text
        assert world.reads == []
    else:
        assert response.json()["user_id"] == str(world.patient.user_id)
        assert world.reads == [(str(world.patient.user_id), str(world.patient.user_id))]  # read as the data owner


def test_mvp_344_an_assigned_clinician_without_mfa_cannot_read_the_patient(world) -> None:
    refused = _get(world, world.patient.user_id, _token(world.assigned, "clinician", mfa=False))
    assert (refused.status_code, refused.json()["detail"]["code"]) == (403, "SUBJECT_FORBIDDEN")
    assert world.reads == []
    own = _get(world, world.patient.user_id, _token(world.patient.user_id, "clinician", mfa=False))
    assert own.status_code == 200  # their own profile needs no second factor


@pytest.mark.parametrize(("hours_ago", "status"), [(71, 200), (72, 200), (73, 403)])
def test_mvp_120_an_acknowledged_crisis_episode_gives_access_for_72_hours(world, hours_ago, status) -> None:
    world.checker.acknowledged[(str(world.stranger), str(world.patient.user_id))] = hours_ago
    assert _get(world, world.patient.user_id, _token(world.stranger, "clinician")).status_code == status


def test_mvp_120_an_unknown_user_looks_like_a_foreign_one(world) -> None:
    headers = _token(world.stranger, "clinician")
    unknown, foreign = (_get(world, user_id, headers) for user_id in (uuid4(), world.patient.user_id))
    assert (unknown.status_code, unknown.json()) == (foreign.status_code, foreign.json()) and unknown.status_code == 403


def test_mvp_120_a_failed_lookup_is_an_error_and_never_an_answer(world) -> None:
    world.checker.error = ConnectionError("database down")
    response = _get(world, world.patient.user_id, _token(world.assigned, "clinician"))
    assert response.status_code == 500 and "pat@" not in response.text and "database down" not in response.text
    assert world.reads == []


@pytest.mark.parametrize("state", ["none", "missing"])
def test_mvp_120_without_a_checker_the_shared_postgres_one_decides(world, monkeypatch, state) -> None:
    """ServiceState has no ``subject_checker``: the running service takes this path."""
    if state == "none":
        world.app.state.service.subject_checker = None
    else:
        del world.app.state.service.subject_checker
    monkeypatch.setattr(mw, "PostgresSubjectAccessChecker", lambda: world.checker)
    for clinician, status in ((world.assigned, 200), (world.stranger, 403)):
        assert _get(world, world.patient.user_id, _token(clinician, "clinician")).status_code == status


def test_mvp_120_no_token_and_a_plain_service_token_are_refused(world) -> None:
    manager = ServiceTokenManager(AuthSettings(secret_key=SECRET), ServiceAuthSettings(service_name="safety-service"))
    service = {"Authorization": f"Bearer {manager.create_service_token('safety-service').token}"}
    for headers in ({}, service):
        assert _get(world, world.patient.user_id, headers).status_code == 401
    assert world.reads == [] and world.audits == []


@pytest.mark.parametrize(("who", "status", "outcome"), [
    ("assigned", 200, AuditOutcome.SUCCESS), ("stranger", 403, AuditOutcome.DENIED)])
def test_mvp_120_every_lookup_is_audited_with_the_caller_and_the_patient(world, who, status, outcome) -> None:
    caller = getattr(world, who)
    assert _get(world, world.patient.user_id, _token(caller, "clinician")).status_code == status
    [(event_type, row)] = world.audits
    assert (event_type, row["resource_type"], row["outcome"]) == (AuditEventType.PHI_READ, "user_profile", outcome)
    assert (row["actor_type"], row["actor_id"], row["subject_user_id"]) == (
        "user", str(caller), str(world.patient.user_id))
    assert row["details"] == {"method": "GET", "route": "/api/v1/users/{user_id:uuid}", "status_code": status}
