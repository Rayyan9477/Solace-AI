"""MVP-120 / MVP-141: clinicians reach only assigned patients; the RLS user becomes the data owner only after authorization."""
from __future__ import annotations

from uuid import UUID, uuid4

import pytest
from fastapi import Depends, FastAPI, HTTPException
from fastapi.testclient import TestClient
from structlog.testing import capture_logs

from solace_common.request_context import get_current_user_id, reset_current_user_id, set_current_user_id
from solace_security import middleware as mw
from solace_security.auth import TokenType
from solace_security.authorization import CLINICIAN_ACK_ACCESS_HOURS, PostgresSubjectAccessChecker
from solace_security.middleware import AuthenticatedUser, authorize_subject, can_access_subject, set_subject_context


class _Checker:
    def __init__(self, assigned=(), acknowledged=()):
        self.assigned, self.acknowledged, self.calls = set(assigned), set(acknowledged), []

    async def is_assigned(self, clinician_id, subject_user_id):
        self.calls.append(("assigned", clinician_id, subject_user_id))
        return (clinician_id, subject_user_id) in self.assigned

    async def acknowledged_recent_episode(self, clinician_id, subject_user_id, *, within_hours=72):
        self.calls.append(("ack", clinician_id, subject_user_id, within_hours))
        return (clinician_id, subject_user_id) in self.acknowledged


class _AllowAll(_Checker):
    """Answers yes to everything, so a refusal can only come from the principal or the subject."""

    async def is_assigned(self, clinician_id, subject_user_id):
        await super().is_assigned(clinician_id, subject_user_id)
        return True


class _DatabaseDown:
    async def is_assigned(self, clinician_id, subject_user_id):
        raise ConnectionError("database down")

    async def acknowledged_recent_episode(self, clinician_id, subject_user_id, *, within_hours=72):
        raise ConnectionError("database down")


def _p(uid, *roles, via=None, token_type=None) -> AuthenticatedUser:
    """With MFA done, so that a refusal here never comes from the missing factor (MVP-344)."""
    return AuthenticatedUser(user_id=str(uid),
                             token_type=token_type or (TokenType.SERVICE if via else TokenType.ACCESS),
                             roles=list(roles), via_service=via, mfa=True)


@pytest.fixture(autouse=True)
def _clean_context():
    reset_current_user_id()
    yield
    reset_current_user_id()


@pytest.mark.asyncio
async def test_self_access_is_allowed_without_a_lookup():
    uid, checker = uuid4(), _Checker()
    assert await can_access_subject(_p(uid, "user"), uid, checker=checker) is True
    assert checker.calls == []


@pytest.mark.asyncio
async def test_self_access_compares_uuids_not_spellings():
    uid = uuid4()
    assert await can_access_subject(_p(uid, "user"), str(uid).upper(), checker=_Checker()) is True
    assert await can_access_subject(_p(str(uid).upper(), "user"), uid, checker=_Checker()) is True


@pytest.mark.asyncio
async def test_unassigned_clinician_is_denied_and_assigned_one_allowed():
    clinician, patient, other = uuid4(), uuid4(), uuid4()
    checker = _Checker(assigned={(str(clinician), str(patient))})
    assert await can_access_subject(_p(clinician, "clinician"), patient, checker=checker) is True
    assert await can_access_subject(_p(clinician, "clinician"), other, checker=checker) is False


@pytest.mark.asyncio
async def test_clinician_who_acknowledged_an_episode_within_72h_is_allowed():
    clinician, patient = uuid4(), uuid4()
    checker = _Checker(acknowledged={(str(clinician), str(patient))})
    assert await can_access_subject(_p(clinician, "clinician"), patient, checker=checker) is True
    assert ("ack", str(clinician), str(patient), 72) in checker.calls
    assert CLINICIAN_ACK_ACCESS_HOURS == 72


@pytest.mark.asyncio
@pytest.mark.parametrize("roles", [("admin",), ("superadmin",), ("system",), ("user",), ("therapist",), ()])
async def test_other_roles_never_reach_another_users_phi(roles):
    checker = _AllowAll()
    assert await can_access_subject(_p(uuid4(), *roles), uuid4(), checker=checker) is False
    assert checker.calls == []


@pytest.mark.asyncio
async def test_obo_principal_reaches_only_its_own_user():
    uid = uuid4()
    principal = _p(uid, "user", via="orchestrator-service")
    assert await can_access_subject(principal, uid, checker=_Checker()) is True
    assert await can_access_subject(principal, uuid4(), checker=_AllowAll()) is False


@pytest.mark.asyncio
@pytest.mark.parametrize("principal", [
    _p(uuid4(), "clinician", via="orchestrator-service"),
    _p(uuid4(), "clinician", via="orchestrator-service", token_type=TokenType.ACCESS),
    _p(uuid4(), "clinician", token_type=TokenType.SERVICE),
    _p(uuid4(), "clinician", token_type=TokenType.API_KEY),
    _p(uuid4(), "clinician", token_type=TokenType.REFRESH),
], ids=["via-service", "access-via-service", "service-token", "api-key", "refresh-token"])
async def test_the_clinician_branch_needs_the_clinicians_own_access_token(principal):
    checker = _AllowAll()
    assert await can_access_subject(principal, uuid4(), checker=checker) is False
    assert checker.calls == []


@pytest.mark.asyncio
@pytest.mark.parametrize("subject", ["not-a-uuid", "", None, 12345678123456781234567812345678])
async def test_non_uuid_subject_is_denied(subject):
    checker = _AllowAll()
    assert await can_access_subject(_p(uuid4(), "clinician"), subject, checker=checker) is False
    assert checker.calls == []


@pytest.mark.asyncio
async def test_a_principal_without_a_uuid_is_denied():
    checker = _AllowAll()
    assert await can_access_subject(_p("dr@test.invalid", "clinician"), uuid4(), checker=checker) is False
    assert await can_access_subject(_p("not-a-uuid", "user"), "not-a-uuid", checker=checker) is False
    assert checker.calls == []


@pytest.mark.asyncio
async def test_without_a_checker_the_database_one_decides(monkeypatch):
    asked = []

    async def is_assigned(self, clinician_id, subject_user_id):
        asked.append((clinician_id, subject_user_id))
        return True

    monkeypatch.setattr(PostgresSubjectAccessChecker, "is_assigned", is_assigned)
    clinician, patient = uuid4(), uuid4()
    assert await can_access_subject(_p(clinician, "clinician"), patient) is True
    assert asked == [(str(clinician), str(patient))]


@pytest.mark.asyncio
async def test_authorize_subject_sets_the_rls_user_to_the_owner_only_after_success():
    clinician, patient, other = uuid4(), uuid4(), uuid4()
    checker = _Checker(assigned={(str(clinician), str(patient))})
    set_current_user_id(str(clinician))
    with pytest.raises(HTTPException) as exc:
        await authorize_subject(_p(clinician, "clinician"), other, checker=checker)
    assert exc.value.status_code == 403
    assert exc.value.detail == {"code": "SUBJECT_FORBIDDEN", "message": "Not permitted for this user"}
    assert get_current_user_id() == str(clinician)
    await authorize_subject(_p(clinician, "clinician"), patient, checker=checker)
    assert get_current_user_id() == str(patient)


@pytest.mark.asyncio
async def test_a_failed_lookup_is_an_error_never_an_answer():
    clinician = uuid4()
    set_current_user_id(str(clinician))
    with pytest.raises(ConnectionError):
        await can_access_subject(_p(clinician, "clinician"), uuid4(), checker=_DatabaseDown())
    with pytest.raises(ConnectionError):
        await authorize_subject(_p(clinician, "clinician"), uuid4(), checker=_DatabaseDown())
    assert get_current_user_id() == str(clinician)


def test_set_subject_context_sets_the_canonical_uuid_and_returns_a_reset_token():
    caller, patient = uuid4(), uuid4()
    set_current_user_id(str(caller))
    token = set_subject_context(str(patient).upper())
    assert get_current_user_id() == str(patient)
    reset_current_user_id(token)
    assert get_current_user_id() == str(caller)


@pytest.mark.parametrize("value", ["jane@test.invalid", "", None, 12345678123456781234567812345678])
def test_set_subject_context_requires_a_uuid(value):
    set_current_user_id("unchanged")
    with pytest.raises(ValueError) as exc:
        set_subject_context(value)
    assert "jane" not in str(exc.value)  # the rejected value may be an e-mail address
    assert get_current_user_id() == "unchanged"


@pytest.mark.asyncio
async def test_a_refusal_is_logged_with_ids_and_a_reason_only():
    clinician, patient = uuid4(), uuid4()
    with capture_logs() as logs:
        await can_access_subject(_p(clinician, "clinician"), patient, checker=_Checker())
        await can_access_subject(_p(clinician, "admin"), patient, checker=_Checker())
        await can_access_subject(_p(clinician, "clinician"), "jane@test.invalid", checker=_Checker())
        await can_access_subject(_p("dr@test.invalid", "clinician"), patient, checker=_Checker())
        await can_access_subject(_p(patient, "user"), patient, checker=_Checker())
    ids = {"user_id": str(clinician), "subject_user_id": str(patient)}
    base = {"event": "subject_access_denied", "log_level": "warning"}
    assert logs == [
        {**base, **ids, "reason": "unassigned"},
        {**base, **ids, "reason": "role"},
        {**base, "user_id": str(clinician), "subject_user_id": None, "reason": "not_a_uuid"},
        {**base, "user_id": None, "subject_user_id": str(patient), "reason": "not_a_uuid"},
    ]


def test_the_owner_set_in_an_async_dependency_or_handler_is_the_rls_user_of_the_handler():
    clinician, patient = uuid4(), uuid4()
    checker = _Checker(assigned={(str(clinician), str(patient))})
    app = FastAPI()

    async def principal() -> AuthenticatedUser:
        set_current_user_id(str(clinician))
        return _p(clinician, "clinician")

    async def subject(user_id: UUID, user: AuthenticatedUser = Depends(principal)) -> None:
        await authorize_subject(user, user_id, checker=checker)

    @app.get("/dependency/{user_id}", dependencies=[Depends(subject)])
    async def by_dependency():
        return get_current_user_id()

    @app.get("/handler/{user_id}")
    async def by_handler(user_id: UUID, user: AuthenticatedUser = Depends(principal)):
        await mw.authorize_subject(user, user_id, checker=checker)
        return get_current_user_id()

    client = TestClient(app)
    for path in ("dependency", "handler"):
        assert client.get(f"/{path}/{patient}").json() == str(patient)
        refused = client.get(f"/{path}/{uuid4()}")
        assert refused.status_code == 403
        assert refused.json() == {"detail": {"code": "SUBJECT_FORBIDDEN", "message": "Not permitted for this user"}}


class _PoolThatMustNotBeUsed:
    def __getattr__(self, name):
        raise AssertionError(f"the pool was used: {name}")


@pytest.mark.asyncio
@pytest.mark.parametrize("clinician,patient", [("dr@test.invalid", str(uuid4())), (str(uuid4()), "not-a-uuid")],
                         ids=["clinician", "patient"])
async def test_the_database_checker_answers_false_for_a_non_uuid_without_a_query(clinician, patient):
    checker = PostgresSubjectAccessChecker(pool=_PoolThatMustNotBeUsed())
    assert await checker.is_assigned(clinician, patient) is False
    assert await checker.acknowledged_recent_episode(clinician, patient) is False
