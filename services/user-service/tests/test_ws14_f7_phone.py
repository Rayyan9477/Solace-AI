"""WS-14.F7: a person gives, reads and removes their own phone number, and a crisis page has it only with their consent."""
from __future__ import annotations

import re
import time
from pathlib import Path
from types import SimpleNamespace
from uuid import uuid4

import jwt
import pytest
from identity_testkit import (
    SECRET,
    bearer,
    build_identity_app,
    client_for,
    install_audit_spy,
    seed_user,
)
from structlog.testing import capture_logs

from solace_security import middleware as mw
from solace_security.auth import AuthSettings, InMemoryTokenBlacklist, JWTManager
from solace_security.service_auth import ServiceAuthSettings, ServiceTokenManager
from src.api import get_subject_checker
from src.api import router as api_router
from src.domain.value_objects import UserRole
from src.internal_api import internal_router

ME, PHONE = "/api/v1/users/me", "+15555550142"


def _token(user_id, role: str = "user") -> dict[str, str]:
    now = int(time.time())
    return bearer(jwt.encode({
        "sub": str(user_id), "user_id": str(user_id), "email": "x@example.com", "role": role, "type": "access",
        "jti": str(uuid4()), "sid": str(uuid4()), "iat": now, "exp": now + 600, "iss": "solace-ai", "aud": "solace-ai-api",
        "roles": [role], "mfa": True, "amr": ["pwd", "otp"]}, SECRET, algorithm="HS256"))


@pytest.fixture
async def world(monkeypatch):
    manager = JWTManager(AuthSettings(secret_key=SECRET), token_blacklist=InMemoryTokenBlacklist())
    monkeypatch.setattr(mw, "_get_jwt_manager", lambda: manager)
    app, state = build_identity_app()
    app.include_router(api_router, prefix="/api/v1")
    app.include_router(internal_router, prefix="/api/v1/internal")
    spy = install_audit_spy(monkeypatch)
    async with client_for(app) as client:
        yield SimpleNamespace(app=app, client=client, state=state, spy=spy)


async def test_ws14_f7_the_owner_sets_reads_and_removes_the_number(world):
    user = await seed_user(world.state)
    headers = _token(user.user_id)
    assert (await world.client.get(ME, headers=headers)).json()["phone_e164"] is None
    with capture_logs() as logs:
        saved = await world.client.put(ME, json={"phone_e164": PHONE}, headers=headers)
        assert (saved.status_code, saved.json()["phone_e164"]) == (200, PHONE)
        other = await world.client.put(ME, json={"display_name": "Pat Two"}, headers=headers)
        assert other.json()["phone_e164"] == PHONE  # what is not sent stays
        assert (await world.client.get(ME, headers=headers)).json()["phone_e164"] == PHONE
        removed = await world.client.put(ME, json={"phone_e164": ""}, headers=headers)
        assert (removed.status_code, removed.json()["phone_e164"]) == (200, None)
    assert (await world.state.user_repository.get_by_id(user.user_id)).phone_number is None
    assert PHONE not in repr(logs) + repr(world.spy.calls)


@pytest.mark.parametrize("number", ["5555550142", "+0555555014", "+1 555 555 0142", "+1555", "+15555550142x", "+1555555014211111",
                                    "\uff0b15555550142", "+1555555014\u0662", "+15555550142\n"])
async def test_ws14_f7_only_e164_is_stored_and_the_answer_does_not_repeat_it(world, number):
    user = await seed_user(world.state)
    refused = await world.client.put(ME, json={"phone_e164": number, "display_name": "Not Saved"}, headers=_token(user.user_id))
    assert (refused.status_code, refused.json()["error"]["code"]) == (422, "VALIDATION_ERROR")
    assert number not in refused.text
    kept = await world.state.user_repository.get_by_id(user.user_id)
    assert (kept.phone_number, kept.display_name) == (None, "Test User")


@pytest.mark.parametrize("role", [UserRole.CLINICIAN, UserRole.ADMIN])
@pytest.mark.parametrize("number", [PHONE, ""])
async def test_ws14_f7_a_staff_number_is_the_operators_to_set(world, role, number):
    """Crisis pages and the proof of who asks for a reset of the second factor rely on it: no session may change it."""
    user = await seed_user(world.state, role=role, phone_number="+15555550100")
    refused = await world.client.put(ME, json={"phone_e164": number, "bio": "x"}, headers=_token(user.user_id, role.value))
    assert (refused.status_code, refused.json()["error"]["code"]) == (403, "PHONE_SET_BY_OPERATOR")
    kept = await world.state.user_repository.get_by_id(user.user_id)
    assert (kept.phone_number, kept.bio) == ("+15555550100", None)
    assert (await world.client.get(ME, headers=_token(user.user_id, role.value))).json()["phone_e164"] == "+15555550100"


async def test_ws14_f7_a_clinician_who_reads_the_profile_does_not_get_the_number(world):
    """It reaches clinicians in a crisis page only, with the person's consent."""
    patient = await seed_user(world.state, phone_number=PHONE)

    class _Assigned:
        async def is_assigned(self, *_):
            return True

        async def acknowledged_recent_episode(self, *_, **__):
            return False

    world.app.dependency_overrides[get_subject_checker] = _Assigned
    seen = await world.client.get(f"/api/v1/users/{patient.user_id}", headers=_token(uuid4(), "clinician"))
    assert seen.status_code == 200 and "phone" not in seen.text and PHONE not in seen.text


async def test_ws14_f7_from_the_request_to_the_patient_line_of_a_crisis_page(world):
    patient = await seed_user(world.state)
    headers = _token(patient.user_id)
    assert (await world.client.put(ME, json={"phone_e164": PHONE}, headers=headers)).status_code == 200
    service = ServiceTokenManager(AuthSettings(secret_key=SECRET), ServiceAuthSettings(service_name="notification-service"))
    pager = bearer(service.create_service_token("notification-service").token)
    care_team = f"/api/v1/internal/users/{patient.user_id}/care-team"

    async def shown():
        body = (await world.client.get(care_team, headers=pager)).json()
        return body["crisis_contact_consent"], body["contact_phone_e164"]

    async def decide(granted: bool):
        said = await world.client.post(f"{ME}/consent", headers=headers, json={
            "consent_type": "crisis_contact", "granted": granted, "version": "1.0"})
        assert said.status_code == 201

    assert await shown() == (False, None)
    await decide(True)
    assert await shown() == (True, PHONE)
    await decide(False)
    assert await shown() == (False, None)
    await decide(True)
    assert (await world.client.put(ME, json={"phone_e164": ""}, headers=headers)).status_code == 200
    assert await shown() == (True, None)


def _runbook(heading: str) -> str:
    text = (Path(__file__).resolve().parents[3] / "docs/runbooks/clinician-onboarding.md").read_text(encoding="utf-8")
    return " ".join(re.search(rf"^### {heading}$(.*?)(?=^#|\Z)", text, re.M | re.S)[1].split())


def test_ws14_f7_a_new_staff_number_is_proved_before_it_is_written_down():
    """The proof before a reset of the second factor calls back on it: a caller with only the password must not plant it."""
    section = _runbook("A clinician with a new phone number")
    proof, record = section.index("Prove who is asking"), section.index("write the new number")
    assert proof < record and "at once" not in section[record:]
    assert "old number" in section[proof:record] and "in person" in section[proof:record] and "second person" in section[proof:record]
    assert "the date" in section[record:] and "strike the old one" in section[record:]
    assert "number of the onboarding" in section[record:]


def test_ws14_f7_a_call_back_before_a_reset_uses_no_number_that_is_struck_or_that_the_person_can_change():
    checks = _runbook("A lost second factor").split("1. Hang up", 1)[1].split("2. On that call", 1)[0]
    assert "already on file" in checks and "last 14 days" in checks
    assert "only while no newer one was written down" in checks  # the number of the onboarding
    patient = _runbook("A lost second factor").split("A patient who lost", 1)[1]
    assert "never on the number in the patient's account" in patient  # PUT /users/me changes it


def test_ws14_f7_a_new_address_is_proved_like_a_new_number():
    """A new account for another mailbox gets the pages and the patients of the old one."""
    section = _runbook("A lost or expired link")
    assert section.index("Prove who is asking") < section.index("create a new account")
