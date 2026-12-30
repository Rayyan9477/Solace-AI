"""WS-14.F7: an assignment can be ended and listed, and nobody leaves the on-call list without somebody hearing of it."""
from __future__ import annotations

import time
from types import SimpleNamespace
from uuid import UUID, uuid4

import jwt
import pytest
from identity_testkit import (
    SECRET,
    bearer,
    build_identity_app,
    client_for,
    install_audit_spy,
    login,
    reauth_headers,
    seed_user,
)

from solace_security import middleware as mw
from solace_security.audit import AuditEventType as E
from solace_security.audit import AuditOutcome as O
from solace_security.auth import AuthSettings, InMemoryTokenBlacklist, JWTManager
from src.api import router as api_router
from src.domain.service import UpdateUserResult
from src.domain.value_objects import AccountStatus, UserRole

ASSIGNMENTS = "/api/v1/admin/assignments"
ON_CALL = "/api/v1/admin/clinicians/{}/on-call"


def _token(role: str = "admin", *, mfa: bool = True, sub: str | None = None) -> dict[str, str]:
    now = int(time.time())
    return bearer(jwt.encode({
        "sub": sub or str(uuid4()), "type": "access", "jti": str(uuid4()), "iat": now, "exp": now + 600, "iss": "solace-ai",
        "aud": "solace-ai-api", "roles": [role], "mfa": mfa, "amr": ["pwd", "otp"] if mfa else ["pwd"]}, SECRET, algorithm="HS256"))


@pytest.fixture
async def world(monkeypatch):
    manager = JWTManager(AuthSettings(secret_key=SECRET), token_blacklist=InMemoryTokenBlacklist())
    monkeypatch.setattr(mw, "_get_jwt_manager", lambda: manager)
    app, state = build_identity_app()
    app.include_router(api_router, prefix="/api/v1")
    spy = install_audit_spy(monkeypatch)
    async with client_for(app) as client:
        yield SimpleNamespace(client=client, state=state, users=state.user_repository, svc=state.user_service, spy=spy)


async def _clinician(world, *, on_call: bool = False, **fields) -> UUID:
    user = await seed_user(world.state, email=f"clin-{uuid4().hex[:8]}@example.com", role=UserRole.CLINICIAN,
                           is_on_call=on_call, **fields)
    return user.user_id


async def _patient(world) -> UUID:
    return (await seed_user(world.state, email=f"pat-{uuid4().hex[:8]}@example.com")).user_id


# --------------------------------------------------------------------------------------------- the end of an assignment


async def test_ws14_f7_an_admin_ends_an_assignment_and_it_counts_at_once(world):
    admin, clinician, other, patient = str(uuid4()), await _clinician(world), await _clinician(world), await _patient(world)
    for one in (clinician, other):
        await world.users.assign_patient_to_clinician(one, patient)
    pair = {"clinician_id": str(clinician), "user_id": str(patient)}
    ended = await world.client.delete(ASSIGNMENTS, params=pair, headers=_token(sub=admin))
    assert (ended.status_code, ended.content) == (204, b"")
    assert not await world.users.is_patient_assigned_to_clinician(clinician, patient)
    assert [one.user_id for one in (await world.svc.get_care_team(patient)).clinicians] == [other]
    [row] = world.spy.calls
    assert (row["event_type"], row["outcome"], row["action"], row["actor_id"], row["resource_type"], row["resource_id"],
            row["subject_user_id"], row["details"]) == (
        E.ADMIN_ASSIGNMENT_CHANGED, O.SUCCESS, f"DELETE {ASSIGNMENTS}", admin, "clinician", str(clinician), str(patient),
        {"role": "clinician", "granted": False})
    again = await world.client.delete(ASSIGNMENTS, params=pair, headers=_token())
    assert (again.status_code, again.json()["error"]["code"]) == (404, "ASSIGNMENT_NOT_FOUND")
    assert len(world.spy.calls) == 1  # nothing changed, so there is no second row


async def test_ws14_f7_an_end_without_an_answer_leaves_a_row(world, monkeypatch):
    async def _down(*_args):
        raise ConnectionError("synthetic")

    monkeypatch.setattr(world.users, "unassign_patient_from_clinician", _down)
    pair = {"clinician_id": str(uuid4()), "user_id": str(uuid4())}
    with pytest.raises(ConnectionError):
        await world.client.delete(ASSIGNMENTS, params=pair, headers=_token())
    [row] = world.spy.calls
    assert (row["event_type"], row["outcome"], row["details"]) == (
        E.ADMIN_ASSIGNMENT_CHANGED, O.ERROR,
        {"role": "clinician", "granted": False, "reason_code": "assignment_unconfirmed"})


@pytest.mark.parametrize("params", [{}, {"clinician_id": str(uuid4())}, {"user_id": str(uuid4())},
                                    {"clinician_id": "x", "user_id": str(uuid4())}])
async def test_ws14_f7_the_end_needs_both_people(world, params):
    assert (await world.client.delete(ASSIGNMENTS, params=params, headers=_token())).status_code == 422


# ----------------------------------------------------------------------------------------------- the list of assignments


async def test_ws14_f7_an_admin_lists_the_patients_of_a_clinician_page_by_page(world):
    clinician, stranger = await _clinician(world), await _clinician(world)
    patients = [await _patient(world) for _ in range(3)]
    for patient in patients:
        await world.users.assign_patient_to_clinician(clinician, patient)
    await world.users.assign_patient_to_clinician(stranger, patients[0])
    seen, offset = [], 0
    for more in (True, False):
        page = await world.client.get(ASSIGNMENTS, headers=_token(),
                                      params={"clinician_id": str(clinician), "limit": 2, "offset": offset})
        assert page.status_code == 200 and page.json()["has_more"] is more
        seen += page.json()["assignments"]
        offset = len(seen)
    assert {one["clinician_id"] for one in seen} == {str(clinician)}
    assert sorted(one["user_id"] for one in seen) == sorted(map(str, patients))
    assert all(set(one) == {"clinician_id", "user_id", "assigned_at"} for one in seen)


async def test_ws14_f7_an_admin_lists_the_clinicians_of_a_patient_and_the_row_names_them(world):
    admin, patient, clinicians = str(uuid4()), await _patient(world), [await _clinician(world) for _ in range(2)]
    for clinician in clinicians:
        await world.users.assign_patient_to_clinician(clinician, patient)
    page = (await world.client.get(ASSIGNMENTS, params={"user_id": str(patient)}, headers=_token(sub=admin))).json()
    assert sorted(one["clinician_id"] for one in page["assignments"]) == sorted(map(str, clinicians))
    assert page["has_more"] is False
    await world.client.get(ASSIGNMENTS, params={"clinician_id": str(clinicians[0])}, headers=_token(sub=admin))
    assert [(row["event_type"], row["outcome"], row["actor_id"], row["resource_type"], row.get("resource_id"), row["subject_user_id"])
            for row in world.spy.calls] == [
        (E.PHI_READ, O.SUCCESS, admin, "clinician_assignment", None, str(patient)),
        (E.PHI_READ, O.SUCCESS, admin, "clinician_assignment", str(clinicians[0]), None)]


@pytest.mark.parametrize("params", [{}, {"clinician_id": str(uuid4()), "user_id": str(uuid4())}])
async def test_ws14_f7_a_list_is_of_one_clinician_or_of_one_patient(world, params):
    refused = await world.client.get(ASSIGNMENTS, params=params, headers=_token())
    assert (refused.status_code, refused.json()["error"]["code"]) == (400, "ONE_PERSON_REQUIRED")


@pytest.mark.parametrize("extra", [{"limit": 0}, {"limit": 101}, {"offset": -1}])
async def test_ws14_f7_a_page_has_a_limit(world, extra):
    assert (await world.client.get(ASSIGNMENTS, params={"user_id": str(uuid4())} | extra, headers=_token())).status_code == 422


@pytest.mark.parametrize("method", ["GET", "DELETE"])
@pytest.mark.parametrize(("role", "mfa"), [("admin", False), ("clinician", True), ("user", True)])
async def test_ws14_f7_only_an_admin_with_a_second_factor_sees_or_ends_one(world, method, role, mfa):
    clinician, patient = await _clinician(world), await _patient(world)
    await world.users.assign_patient_to_clinician(clinician, patient)
    params = {"user_id": str(patient)} | ({"clinician_id": str(clinician)} if method == "DELETE" else {})
    refused = await world.client.request(method, ASSIGNMENTS, params=params, headers=_token(role, mfa=mfa, sub=str(clinician)))
    assert refused.status_code == 403
    assert await world.users.is_patient_assigned_to_clinician(clinician, patient)
    [row] = world.spy.calls
    assert row["outcome"] == O.DENIED


# ------------------------------------------------------------------------------------------- nobody leaves without a word


async def test_ws14_f7_a_person_on_call_cannot_delete_their_account(world):
    user = await seed_user(world.state, email="dana@example.com", role=UserRole.CLINICIAN, is_on_call=True)
    user_id = user.user_id
    patient = await _patient(world)
    await world.users.assign_patient_to_clinician(user_id, patient)
    result = await world.svc.delete_user(user_id, reason="user_request")
    assert (result.success, result.error_code) == (False, "ON_CALL")
    assert await world.users.is_patient_assigned_to_clinician(user_id, patient)  # nothing is erased
    assert (await world.users.get_by_id(user_id)).is_on_call is True
    await world.svc.set_on_call_status(user_id, False)
    assert (await world.svc.delete_user(user_id, reason="user_request")).success


async def test_ws14_f7_the_answer_says_to_ask_an_admin_and_the_session_goes_on(world):
    user = await seed_user(world.state, email="dana@example.com")
    async with client_for(world.client._transport.app) as c:
        tokens = await login(c, email="dana@example.com")
        world.users._users[user.user_id].is_on_call = True
        world.spy.calls.clear()
        refused = await c.delete("/api/v1/users/me", headers=await reauth_headers(c, tokens))
        assert (refused.status_code, refused.json()["error"]["code"]) == (409, "ON_CALL")
        assert "ask an admin" in refused.json()["error"]["message"].lower()
        assert (await c.get("/api/v1/users/me", headers=bearer(tokens["access_token"]))).status_code == 200
    assert [(row["outcome"], row["details"].get("reason_code")) for row in world.spy.calls
            if row["action"] == "DELETE /api/v1/users/me"] == [(O.DENIED, "on_call")]


async def test_ws14_f7_an_operator_can_still_erase_somebody_on_call(world):
    """``scripts.erase_accounts`` after a restore: the person was erased before, and the operator looks at the roster."""
    clinician = await _clinician(world, on_call=True)
    assert (await world.svc.delete_user(clinician, reason="admin_request")).success


async def _take_off(world, clinician: UUID, *, old_route: bool = False):
    if old_route:
        return await world.client.put(f"/api/v1/users/{clinician}/on-call", json={"is_on_call": False}, headers=_token())
    return await world.client.put(ON_CALL.format(clinician), json={"on_call": False, "backup": False}, headers=_token())


@pytest.mark.parametrize("old_route", [False, True])
async def test_ws14_f7_the_admin_who_takes_the_last_primary_off_is_warned_and_not_stopped(world, old_route):
    first, last = await _clinician(world, on_call=True), await _clinician(world, on_call=True)
    assert (await world.client.put(ON_CALL.format(await _clinician(world)), json={"on_call": True, "backup": True},
                                   headers=_token())).status_code == 204
    assert (await _take_off(world, first, old_route=old_route)).status_code == 204
    warned = await _take_off(world, last, old_route=old_route)
    assert (warned.status_code, warned.json()["warning"]["code"]) == (200, "NO_PRIMARY_ON_CALL")
    assert (await world.users.get_by_id(last)).is_on_call is False
    assert [row["outcome"] for row in world.spy.calls] == [O.SUCCESS] * 3


async def test_ws14_f7_a_primary_who_becomes_a_backup_leaves_a_gap_too(world):
    only = await _clinician(world, on_call=True)
    warned = await world.client.put(ON_CALL.format(only), json={"on_call": True, "backup": True}, headers=_token())
    assert (warned.status_code, warned.json()["warning"]["code"]) == (200, "NO_PRIMARY_ON_CALL")
    assert (await world.client.put(ON_CALL.format(only), json={"on_call": True, "backup": False},
                                   headers=_token())).status_code == 204


async def test_ws14_f7_an_admin_hears_when_nobody_can_count(world, monkeypatch):
    clinician = await _clinician(world, on_call=True)

    async def _down():
        raise ConnectionError("synthetic")

    monkeypatch.setattr(world.users, "list_on_call_roster", _down)
    warned = await _take_off(world, clinician)
    assert (warned.status_code, warned.json()["warning"]["code"]) == (200, "ON_CALL_COVER_UNKNOWN")


async def test_ws14_f7_a_gap_that_was_there_before_is_no_news(world):
    """The alert NoPrimaryOnCall says it already; the warning is for the change that made the gap."""
    backup = await _clinician(world)
    assert (await world.client.put(ON_CALL.format(backup), json={"on_call": True, "backup": True},
                                   headers=_token())).status_code == 204
    assert (await _take_off(world, backup)).status_code == 204


async def test_ws14_f7_a_change_that_failed_has_no_warning(world, monkeypatch):
    async def _fail(*_args, **_kwargs):
        return UpdateUserResult(error="x", error_code="UPDATE_FAILED")

    monkeypatch.setattr(world.svc, "set_on_call_status", _fail)
    assert (await _take_off(world, uuid4())).status_code == 500


async def test_ws14_f7_only_an_active_primary_counts(world):
    await _clinician(world, on_call=True, status=AccountStatus.SUSPENDED)
    assert await world.svc.count_on_call_primaries() == 0
    await _clinician(world, on_call=True)
    assert await world.svc.count_on_call_primaries() == 1
