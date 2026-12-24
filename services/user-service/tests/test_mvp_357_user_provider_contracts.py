"""MVP-357 (provider side, WS-05 request 10): notification__user contracts verify against the real internal router."""
from __future__ import annotations

from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from uuid import UUID, uuid4

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from fixtures import (
    InMemoryConsentRepository,
    InMemoryUserPreferencesRepository,
    InMemoryUserRepository,
)

from solace_security import middleware as mw
from solace_security.auth import AuthSettings, InMemoryTokenBlacklist, JWTManager
from solace_security.service_auth import ServiceAuthSettings, ServiceTokenManager
from solace_testing.contracts import load_contracts, verify_provider
from src.domain.entities import User
from src.domain.service import UserService
from src.domain.value_objects import AccountStatus, ConsentRecord, ConsentType, UserRole
from src.internal_api import internal_router

CONTRACTS = Path(__file__).resolve().parents[3] / "tests" / "contracts" / "notification__user"
SECRET = "test-secret-key-32-bytes-long!!!"


def _auth_headers(consumer: str) -> dict[str, str]:
    """A real service token: a permission change that stops the pager must fail this check."""
    service = f"{consumer}-service"
    manager = ServiceTokenManager(AuthSettings(secret_key=SECRET), ServiceAuthSettings(service_name=service))
    return {"Authorization": f"Bearer {manager.create_service_token(service).token}",
            "X-Request-ID": str(uuid4()), "X-Correlation-ID": str(uuid4())}


def _care_team_id() -> UUID:
    """The patient of the contract that expects 200; every other contract's user stays unknown."""
    ids = [c.request.path_example["user_id"] for c in load_contracts(CONTRACTS)
           if c.response.status == 200 and c.request.path_example]
    assert len(ids) == 1
    return UUID(ids[0])


@pytest.fixture
async def world(monkeypatch):
    manager = JWTManager(AuthSettings(secret_key=SECRET), token_blacklist=InMemoryTokenBlacklist())
    monkeypatch.setattr(mw, "_get_jwt_manager", lambda: manager)
    users, consents = InMemoryUserRepository(), InMemoryConsentRepository()
    svc = UserService(user_repository=users, preferences_repository=InMemoryUserPreferencesRepository(),
                      consent_repository=consents)
    patient = await users.save(User(user_id=_care_team_id(), email="patient@test.invalid", password_hash="x",
                                    display_name="Seed", phone_number="+15555550199", status=AccountStatus.ACTIVE))
    clinician = await users.save(User(email="clin@test.invalid", password_hash="x", display_name="Dr On",
                                      role=UserRole.CLINICIAN, status=AccountStatus.ACTIVE, is_on_call=True,
                                      phone_number="+15555550100", email_verified=True))
    await users.assign_patient_to_clinician(clinician.user_id, patient.user_id)
    app = FastAPI()
    app.include_router(internal_router, prefix="/api/v1/internal")
    app.state.service = SimpleNamespace(user_service=svc)
    return SimpleNamespace(app=app, consents=consents, patient=patient, clinician=clinician)


def _care_team(world) -> dict:
    response = TestClient(world.app).get(f"/api/v1/internal/users/{world.patient.user_id}/care-team",
                                         headers=_auth_headers("notification"))
    assert response.status_code == 200
    body = response.json()
    assert [c["user_id"] for c in body["clinicians"]] == [str(world.clinician.user_id)]
    return body


def _identity(body: dict) -> tuple:
    return (body["crisis_contact_consent"], body["display_name"], body["contact_email"], body["contact_phone_e164"])


async def _grant(world, *, expires_at: datetime | None = None, age: timedelta = timedelta()) -> None:
    await world.consents.save(ConsentRecord(consent_id=uuid4(), user_id=world.patient.user_id,
                                            consent_type=ConsentType.CRISIS_CONTACT, granted=True, version="1.0",
                                            granted_at=datetime.now(UTC) - age, expires_at=expires_at))


async def test_notification__user_contracts_verify_against_the_internal_api(world) -> None:
    results = verify_provider(world.app, CONTRACTS, auth_headers=_auth_headers)
    assert len(results) == len(load_contracts(CONTRACTS)) >= 2


async def test_notification__user_care_team_with_a_crisis_contact_grant_names_the_patient(world) -> None:
    await _grant(world, expires_at=datetime.now(UTC) + timedelta(days=1))
    assert _identity(_care_team(world)) == (True, "Seed", "patient@test.invalid", "+15555550199")
    assert verify_provider(world.app, CONTRACTS, auth_headers=_auth_headers)


async def test_mvp_220_an_expired_grant_withholds_the_contact_details_and_keeps_the_clinicians(world) -> None:
    await _grant(world, age=timedelta(days=2))  # an older grant without an expiry must not come back
    await _grant(world, expires_at=datetime.now(UTC) - timedelta(minutes=1), age=timedelta(days=1))
    assert _identity(_care_team(world)) == (False, None, None, None)
