"""WS-13.F5: account changes, profile writes, erasure reads and deletions that stop half way are in the audit trail."""
from __future__ import annotations

import asyncio
import json
import time
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace
from typing import Any
from uuid import UUID, uuid4

import jwt
import pytest
from fixtures import InMemoryErasureRequestRepository
from identity_testkit import (
    PASSWORD,
    SECRET,
    bearer,
    build_identity_app,
    client_for,
    install_audit_spy,
    login,
    reauth_headers,
    seed_user,
)
from structlog.testing import capture_logs

import src.main as main
from solace_events.errors import EventPublishError
from solace_events.schemas import UserErasureCompletedKafkaEvent
from solace_security import audit_runtime
from solace_security import middleware as mw
from solace_security.audit import AuditEventType as E
from solace_security.audit import AuditOutcome as O
from solace_security.auth import AuthSettings, InMemoryTokenBlacklist, JWTManager
from solace_security.service_auth import ServiceAuthSettings, ServiceTokenManager
from src.api import router as api_router
from src.domain.value_objects import UserRole

V1 = "/api/v1"
ME, PREFERENCES = f"{V1}/users/me", f"{V1}/users/me/preferences"
REGISTER, VERIFY = f"{V1}/auth/register", f"{V1}/auth/verify-email"
ERASURE = f"{V1}/admin/erasure-requests"
SETUP = f"{V1}/users/account-setup"
ADDRESS = "zoe.audit@example.com"
DELAYS = (timedelta(hours=1), timedelta(hours=23))

# --- Every route ----------------------------------------------------------------------------------------------------------

_STAFF = "contact data of clinicians on call, no patient"
_PROBE = "a probe, the metrics or the API description of the shared runtime"
NO_ROW = {
    ("POST", f"{V1}/auth/resend-verification"): "signs nobody in and always answers the same; the link that it mails has its row",
    ("POST", f"{V1}/auth/password/forgot"): "signs nobody in and always answers the same; the link that it mails has its row",
    ("GET", f"{V1}/users/on-call-clinicians"): _STAFF,
    ("GET", f"{V1}/internal/clinicians/on-call"): _STAFF,
    ("GET", "/.well-known/jwks.json"): "the public keys",
    **{("GET", path): _PROBE for path in ("/live", "/ready", "/health", "/metrics", "/openapi.json", "/docs",
                                          "/docs/oauth2-redirect", "/redoc")},
}
AUDITED = {
    *((("GET", path)) for path in (
        ME, PREFERENCES, f"{ME}/consent", f"{V1}/users/{{user_id:uuid}}", f"{ERASURE}/{{request_id}}",
        f"{V1}/internal/users/{{user_id}}/care-team", f"{V1}/auth/oauth/google/start",
        f"{V1}/auth/oauth/google/callback")),
    *((("PUT", path)) for path in (
        ME, PREFERENCES, f"{V1}/users/{{user_id}}/on-call", f"{V1}/admin/clinicians/{{user_id}}/on-call")),
    ("GET", f"{V1}/admin/assignments"), ("DELETE", f"{V1}/admin/assignments"),
    ("DELETE", ME),
    *((("POST", path)) for path in (
        REGISTER, VERIFY, f"{ME}/password", f"{ME}/consent", f"{V1}/users/account-setup", f"{V1}/admin/assignments",
        *(f"{V1}/auth/{name}" for name in (
            "login", "refresh", "reauth", "logout", "revoke-token", "password/reset", "oauth/google/exchange",
            "oauth/google/link", "mfa/verify", "mfa/enroll/start", "mfa/enroll/confirm", "mfa/recovery-codes")))),
}


def _running_routes() -> dict[tuple[str, str], Any]:
    return {(method, route.path): route for route in main.app.routes for method in route.methods if method != "HEAD"}


def _codes(code):
    yield code
    for constant in code.co_consts:
        if hasattr(constant, "co_names"):
            yield from _codes(constant)


def _reached(function, seen: set) -> set[str]:
    """The names and texts that a handler uses, itself or through the functions of this service that it names."""
    if function in seen:
        return set()
    seen.add(function)
    found: set[str] = set()
    for code in _codes(function.__code__):
        found |= {constant for constant in code.co_consts if isinstance(constant, str)}
        for name in code.co_names:
            found.add(name)
            used = function.__globals__.get(name)
            if isinstance(used, str):
                found.add(used)
            elif getattr(used, "__module__", "").startswith("src.") and hasattr(used, "__code__"):
                found |= _reached(used, seen)
    return found


def _writes_a_row(method: str, route) -> bool:
    """A dependency writes it, or the handler does: a row of the trail names the method and the path of its route."""
    if any("audit_phi" in getattr(sub.call, "__qualname__", "") for sub in route.dependant.dependencies):
        return True
    reached = _reached(getattr(route.endpoint, "__wrapped__", route.endpoint), set())
    return f"{method} {route.path}" in reached and any(name.lstrip("_").startswith("audit") for name in reached)


def test_every_route_of_the_running_service_is_audited_or_says_why_not() -> None:
    routes = _running_routes()
    assert set(routes) == AUDITED | set(NO_ROW) and not AUDITED & set(NO_ROW)


@pytest.mark.parametrize("key", sorted(AUDITED), ids=" ".join)
def test_a_route_that_is_listed_as_audited_writes_a_row(key) -> None:
    assert _writes_a_row(key[0], _running_routes()[key])


def test_the_check_of_the_routes_sees_one_that_writes_none() -> None:
    routes = _running_routes()
    assert [key for key in NO_ROW if key[1].startswith(V1) and _writes_a_row(key[0], routes[key])] == []


# --- The routes with real tokens --------------------------------------------------------------------------------------------


class _Plane:
    def __init__(self) -> None:
        self.down = False

    async def publish(self, event, *, conn=None):
        if self.down:
            raise EventPublishError("synthetic")
        return event.metadata.event_id


@pytest.fixture
async def world(monkeypatch):
    manager = JWTManager(AuthSettings(secret_key=SECRET), token_blacklist=InMemoryTokenBlacklist())
    monkeypatch.setattr(mw, "_get_jwt_manager", lambda: manager)
    spy = install_audit_spy(monkeypatch)
    app, state = build_identity_app()
    app.include_router(api_router, prefix=V1)
    svc = state.user_service
    svc._erasure_requests, svc._event_plane = InMemoryErasureRequestRepository(), _Plane()
    async with client_for(app) as client:
        yield SimpleNamespace(app=app, state=state, svc=svc, spy=spy, client=client, plane=svc._event_plane,
                              requests=svc._erasure_requests)
    for call in spy.calls:
        assert audit_runtime.sanitize_details(call["details"]) == call["details"], call
        assert not any(text in repr(call) for text in ("@", "example.com", PASSWORD, "Zoe", "zz-private")), call


def _token(*roles: str, sub: str, mfa: bool = True) -> dict[str, str]:
    now = int(time.time())
    return bearer(jwt.encode({"sub": sub, "type": "access", "jti": str(uuid4()), "iat": now, "exp": now + 600,
                              "iss": "solace-ai", "aud": "solace-ai-api", "roles": list(roles), "mfa": mfa,
                              "amr": ["pwd", "otp"] if mfa else ["pwd"]}, SECRET, algorithm="HS256"))


def _through(service: str, *, sub: str) -> dict[str, str]:
    """An on-behalf-of token of ``service`` for the user ``sub``."""
    manager = ServiceTokenManager(AuthSettings(secret_key=SECRET), ServiceAuthSettings(service_name=service))
    return bearer(manager.create_service_token(service, on_behalf_of=sub).token)


def _who(call) -> tuple:
    return call["actor_type"], call["actor_id"], call["subject_user_id"]


async def _signed_in(world):
    user = await seed_user(world.state)
    headers = bearer((await login(world.client))["access_token"])
    world.spy.calls.clear()
    return str(user.user_id), headers


async def _late(monkeypatch, *, hold: asyncio.Event) -> list:
    begun: list = []

    async def audit(event_type, **kwargs):
        begun.append((event_type, kwargs))
        await hold.wait()

    monkeypatch.setattr(audit_runtime, "audit", audit)
    return begun


# --- U2: the profile and the preferences --------------------------------------------------------------------------------------


@pytest.mark.parametrize(("path", "resource", "body"), [
    (ME, "user_profile", {"bio": "zz-private", "locale": "en-US"}), (ME, "user_profile", {}),
    (PREFERENCES, "user_preferences", {"accessibility_screen_reader": True}), (PREFERENCES, "user_preferences", {}),
], ids=["profile", "profile-empty", "preferences", "preferences-empty"])
async def test_a_change_of_the_own_data_leaves_one_write_row_also_when_nothing_changes(world, path, resource, body) -> None:
    uid, headers = await _signed_in(world)
    assert (await world.client.put(path, json=body, headers=headers)).status_code == 200
    [call] = world.spy.calls
    assert (call["event_type"], call["outcome"], call["resource_type"], call["action"]) == (
        E.PHI_WRITE, O.SUCCESS, resource, f"PUT {path}")
    assert _who(call) == ("user", uid, uid)


@pytest.mark.parametrize(("path", "method"), [(ME, "update_user"), (PREFERENCES, "update_preferences")])
async def test_a_change_that_is_refused_with_a_400_leaves_one_failure_row(world, monkeypatch, path, method) -> None:
    uid, headers = await _signed_in(world)

    async def refused(*_args, **_kw):
        return SimpleNamespace(success=False, user=None, preferences=None, error_code="VALIDATION_ERROR")

    monkeypatch.setattr(world.svc, method, refused)
    assert (await world.client.put(path, json={}, headers=headers)).status_code == 400
    [call] = world.spy.calls
    assert (call["event_type"], call["outcome"], call["details"]["status_code"]) == (E.PHI_WRITE, O.FAILURE, 400)
    assert _who(call) == ("user", uid, uid)


async def test_an_invalid_profile_leaves_a_row_without_the_text(world) -> None:
    _, headers = await _signed_in(world)
    assert (await world.client.put(ME, json={"bio": "<zz-private>"}, headers=headers)).status_code == 422
    [call] = world.spy.calls
    assert (call["outcome"], call["details"]["status_code"]) == (O.FAILURE, 422)


# --- U1: the state of an erasure ----------------------------------------------------------------------------------------------


async def _erased(world) -> tuple[str, UUID]:
    """A deleted user and the erasure request, for which one service has reported its stores."""
    user = await seed_user(world.state, email=f"{uuid4().hex}@example.com")
    result = await world.svc.delete_user(user.user_id, reason="admin_request")
    await world.svc.handle_erasure_completed(UserErasureCompletedKafkaEvent(
        user_id=user.user_id, service_name="safety-service", erasure_request_id=result.erasure_request_id,
        stores={"safety_plans": 1}, completed_at=datetime.now(UTC)))
    world.spy.calls.clear()
    return str(user.user_id), result.erasure_request_id


async def test_the_state_of_an_erasure_names_the_admin_and_the_patient(world) -> None:
    patient, request_id = await _erased(world)
    admin = str(uuid4())
    response = await world.client.get(f"{ERASURE}/{request_id}", headers=_token("admin", sub=admin))
    assert response.status_code == 200 and response.json()["user_id"] == patient
    [call] = world.spy.calls
    assert (call["event_type"], call["outcome"], call["resource_type"], call["action"]) == (
        E.PHI_READ, O.SUCCESS, "erasure_request", f"GET {ERASURE}/{{request_id}}")
    assert _who(call) == ("user", admin, patient)
    assert "safety_plans" not in repr(call)


@pytest.mark.parametrize(("roles", "mfa", "known", "status"), [
    (("clinician",), True, True, 403), (("admin",), False, True, 403), (("admin",), True, False, 404),
], ids=["role", "mfa", "unknown"])
async def test_a_refused_look_at_an_erasure_is_a_denied_row_without_a_patient(world, roles, mfa, known, status) -> None:
    patient, request_id = await _erased(world)
    caller = str(uuid4())
    response = await world.client.get(
        f"{ERASURE}/{request_id if known else uuid4()}", headers=_token(*roles, sub=caller, mfa=mfa))
    assert response.status_code == status
    [call] = world.spy.calls
    assert (call["event_type"], call["outcome"], call["details"]["status_code"]) == (E.PHI_READ, O.DENIED, status)
    assert _who(call) == ("user", caller, None) and patient not in repr(call)


# --- U3: a deletion that stops half way ------------------------------------------------------------------------------------------


async def _down(*_args, **_kw):
    raise ConnectionError("synthetic-secret")


def _deletions(spy) -> list[tuple]:
    return [(call["outcome"], call["action"]) for call in spy.calls if call["event_type"] is E.ACCOUNT_DELETED]


async def test_a_deletion_whose_last_step_fails_is_partial_and_names_what_is_gone(world) -> None:
    user = await seed_user(world.state)
    await world.svc.update_preferences(user.user_id, theme="dark")
    headers = await reauth_headers(world.client, await login(world.client))
    world.spy.calls.clear()
    world.plane.down = True
    assert (await world.client.delete(ME, headers=headers)).status_code == 503
    assert await world.state.preferences_repository.get_by_user_id(user.user_id) is None
    [call] = world.spy.calls
    assert (call["event_type"], call["outcome"], call["action"]) == (E.ACCOUNT_DELETED, O.PARTIAL, "delete_user")
    assert _who(call) == ("user", str(user.user_id), str(user.user_id))
    details = dict(call["details"])
    # The links and the second factor go with the last step, which was undone.
    assert details.pop("stores") == "account_tokens,clinician_assignments,identity_reset_tokens,user_preferences"
    assert details.pop("count") >= 1 and UUID(details.pop("erasure_request_id"))
    assert details == {"reason_code": "last_step_failed"}
    assert await world.state.user_repository.get_by_id(user.user_id) is not None


async def test_a_store_that_fails_makes_the_deletion_partial_and_is_not_listed_as_erased(world, monkeypatch) -> None:
    user = await seed_user(world.state)
    monkeypatch.setattr(world.state.user_repository, "delete_assignments_for_user", _down)
    assert (await world.svc.delete_user(user.user_id, reason="admin_request")).error_code == "DELETE_FAILED"
    [call] = world.spy.calls
    assert (call["outcome"], call["actor_type"], call["actor_id"]) == (O.PARTIAL, "system", "user-service")
    assert call["details"] == {"stores": "account_tokens,identity_reset_tokens,user_preferences", "count": 0,
                               "reason_code": "store_failed"}
    assert "synthetic-secret" not in repr(call)


async def test_a_deletion_in_which_no_store_answered_is_an_error(world, monkeypatch) -> None:
    user = await seed_user(world.state)
    erasure = world.svc._get_user_data_erasure()
    monkeypatch.setattr(erasure, "_deleters", dict.fromkeys(erasure.store_names, _down))
    assert (await world.svc.delete_user(user.user_id)).error_code == "DELETE_FAILED"
    [call] = world.spy.calls
    assert (call["outcome"], call["details"]) == (O.ERROR, {"stores": "", "count": 0, "reason_code": "store_failed"})


async def test_an_account_that_another_request_ended_meanwhile_leaves_what_this_one_erased(world, monkeypatch) -> None:
    user = await seed_user(world.state)

    async def gone(*_args, **_kw):
        return False

    monkeypatch.setattr(world.requests, "finalize", gone)
    assert (await world.svc.delete_user(user.user_id)).error_code == "USER_NOT_FOUND"
    [call] = world.spy.calls
    assert (call["outcome"], call["details"]["reason_code"]) == (O.PARTIAL, "account_gone")


async def test_a_deletion_that_never_began_leaves_no_row_and_the_retry_one_success(world, monkeypatch) -> None:
    user = await seed_user(world.state)
    with monkeypatch.context() as outage:
        outage.setattr(world.state.user_repository, "get_by_id", _down)
        assert (await world.svc.delete_user(user.user_id)).error_code == "DELETE_FAILED"
    assert _deletions(world.spy) == []
    world.plane.down = True
    await world.svc.delete_user(user.user_id)
    world.plane.down = False
    assert (await world.svc.delete_user(user.user_id)).success
    assert (await world.svc.delete_user(user.user_id)).error_code == "USER_NOT_FOUND"
    assert _deletions(world.spy) == [(O.PARTIAL, "delete_user"), (O.SUCCESS, "delete_user")]


def _hangs(reached: asyncio.Event):
    async def hang(*_args, **_kw):
        reached.set()
        await asyncio.Event().wait()

    return hang


async def _cancelled(work, reached: asyncio.Event) -> list[dict]:
    """Cancel ``work`` where it hangs, and return what was logged."""
    with capture_logs() as logs:
        task = asyncio.create_task(work)
        async with asyncio.timeout(20):
            await reached.wait()
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
    return logs


async def test_a_deletion_that_is_cancelled_in_its_last_step_is_partial(world, monkeypatch) -> None:
    user, reached = await seed_user(world.state), asyncio.Event()
    monkeypatch.setattr(world.requests, "finalize", _hangs(reached))
    logs = await _cancelled(world.svc.delete_user(user.user_id), reached)
    [call] = world.spy.calls
    assert (call["event_type"], call["outcome"], call["action"]) == (E.ACCOUNT_DELETED, O.PARTIAL, "delete_user")
    assert _who(call) == ("user", str(user.user_id), str(user.user_id))
    details = dict(call["details"])
    assert UUID(details.pop("erasure_request_id"))  # the commit may have worked
    assert details == {"stores": "account_tokens,clinician_assignments,identity_reset_tokens,user_preferences", "count": 0,
                       "reason_code": "cancelled"}
    [line] = [line for line in logs if line["event"] == "user_deletion_failed"]
    assert line["error_type"] == "CancelledError"


@pytest.mark.parametrize(("hanging", "outcome", "stores"), [
    ("clinician_assignments", O.PARTIAL, "user_preferences"), ("user_preferences", O.ERROR, ""),
], ids=["second-store", "first-store"])
async def test_a_deletion_that_is_cancelled_in_a_store_names_the_stores_before_it(
    world, monkeypatch, hanging, outcome, stores,
) -> None:
    user, reached = await seed_user(world.state), asyncio.Event()
    monkeypatch.setitem(world.svc._get_user_data_erasure()._deleters, hanging, _hangs(reached))
    await _cancelled(world.svc.delete_user(user.user_id), reached)
    [call] = world.spy.calls
    assert (call["outcome"], call["details"]) == (outcome, {"stores": stores, "count": 0, "reason_code": "cancelled"})


async def test_a_cancellation_that_a_client_raises_by_itself_leaves_the_row_too(world, monkeypatch) -> None:
    user = await seed_user(world.state)

    async def raises(*_args, **_kw):
        raise asyncio.CancelledError

    monkeypatch.setattr(world.requests, "finalize", raises)
    with pytest.raises(asyncio.CancelledError):
        await world.svc.delete_user(user.user_id)
    assert _deletions(world.spy) == [(O.PARTIAL, "delete_user")]


async def test_a_deletion_that_is_cancelled_before_it_began_leaves_no_row(world, monkeypatch) -> None:
    user, reached = await seed_user(world.state), asyncio.Event()
    monkeypatch.setattr(world.state.user_repository, "get_by_id", _hangs(reached))
    await _cancelled(world.svc.delete_user(user.user_id), reached)
    assert world.spy.calls == []


@pytest.mark.parametrize("ending", ["account-gone", "store-failed", "last-step-failed", "deleted"])
async def test_a_deletion_that_is_cancelled_while_its_row_is_written_has_that_row_only(world, monkeypatch, ending) -> None:
    user, writing, rows = await seed_user(world.state), asyncio.Event(), []

    async def audit(event_type, **kwargs):
        rows.append(kwargs["details"].get("reason_code"))
        writing.set()
        await asyncio.sleep(0.2)

    async def gone(*_args, **_kw):
        return False

    monkeypatch.setattr(audit_runtime, "audit", audit)
    if ending == "account-gone":
        monkeypatch.setattr(world.requests, "finalize", gone)
    if ending == "store-failed":
        monkeypatch.setattr(world.state.user_repository, "delete_assignments_for_user", _down)
    world.plane.down = ending == "last-step-failed"
    await _cancelled(world.svc.delete_user(user.user_id), writing)
    assert rows == [None if ending == "deleted" else ending.replace("-", "_")]


async def test_a_hanging_trail_holds_the_answer_to_a_failed_deletion_back_for_a_second_at_most(world, monkeypatch) -> None:
    user, hold = await seed_user(world.state), asyncio.Event()
    begun = await _late(monkeypatch, hold=hold)
    world.plane.down = True
    started = time.monotonic()
    assert (await world.svc.delete_user(user.user_id)).error_code == "DELETE_FAILED"
    assert time.monotonic() - started < 4 and len(begun) == 1
    hold.set()


# --- The repeat of an erasure ------------------------------------------------------------------------------------------------------


async def _repeat(world, **after: float) -> int:
    world.requests.now = lambda: datetime.now(UTC) + timedelta(**after)
    return await world.svc.repeat_due_erasures(DELAYS)


async def test_the_repeat_of_an_erasure_leaves_a_row_with_the_patient(world) -> None:
    patient, request_id = await _erased(world)
    assert await _repeat(world, hours=2) == 1
    [call] = world.spy.calls
    assert (call["event_type"], call["outcome"], call["action"], call["resource_type"]) == (
        E.ACCOUNT_ERASED_IN_SERVICE, O.SUCCESS, "repeat_erasure", "user_data")
    assert _who(call) == ("service", "user-service", patient)
    assert call["details"] == {
        "service": "user-service", "stores": "account_tokens,clinician_assignments,identity_reset_tokens,user_preferences",
        "count": 0, "erasure_request_id": str(request_id), "attempt": 1}


async def test_what_the_repeat_erased_is_in_the_trail_also_when_the_event_cannot_be_published(world) -> None:
    patient, _ = await _erased(world)
    world.plane.down = True
    assert await _repeat(world, hours=2) == 0
    assert [(call["outcome"], call["subject_user_id"]) for call in world.spy.calls] == [(O.SUCCESS, patient)]


async def test_a_repeat_in_which_a_store_fails_is_partial(world, monkeypatch) -> None:
    patient, _ = await _erased(world)
    erasure = world.svc._get_user_data_erasure()
    monkeypatch.setitem(erasure._deleters, "user_preferences", _down)
    assert await _repeat(world, hours=2) == 0
    [call] = world.spy.calls
    assert (call["outcome"], call["subject_user_id"], call["details"]["stores"]) == (
        O.PARTIAL, patient, "account_tokens,clinician_assignments,identity_reset_tokens")
    assert call["details"]["reason_code"] == "store_failed"


async def test_a_repeat_in_which_no_store_answered_is_an_error(world, monkeypatch) -> None:
    patient, _ = await _erased(world)
    erasure = world.svc._get_user_data_erasure()
    monkeypatch.setattr(erasure, "_deleters", dict.fromkeys(erasure.store_names, _down))
    assert await _repeat(world, hours=2) == 0
    [call] = world.spy.calls
    assert (call["outcome"], call["subject_user_id"], call["details"]["stores"], call["details"]["count"]) == (
        O.ERROR, patient, "", 0)
    assert call["details"]["reason_code"] == "store_failed"


@pytest.mark.parametrize(("hanging", "outcome", "stores"), [
    ("clinician_assignments", O.PARTIAL, "user_preferences"), ("user_preferences", O.ERROR, ""),
], ids=["second-store", "first-store"])
async def test_a_repeat_that_is_cancelled_in_a_store_names_the_stores_before_it(
    world, monkeypatch, hanging, outcome, stores,
) -> None:
    (patient, request_id), reached = await _erased(world), asyncio.Event()
    monkeypatch.setitem(world.svc._get_user_data_erasure()._deleters, hanging, _hangs(reached))
    await _cancelled(_repeat(world, hours=2), reached)
    for _ in range(100):  # the repeat runs in a task of its own, which is not waited for
        if world.spy.calls:
            break
        await asyncio.sleep(0.01)
    [call] = world.spy.calls
    assert (call["event_type"], call["outcome"], call["subject_user_id"]) == (E.ACCOUNT_ERASED_IN_SERVICE, outcome, patient)
    assert call["details"] == {"service": "user-service", "stores": stores, "count": 0, "attempt": 1,
                               "erasure_request_id": str(request_id), "reason_code": "cancelled"}


# --- A refused change by staff -------------------------------------------------------------------------------------------------------

ON_CALL, OWN_ON_CALL = f"{V1}/admin/clinicians/{{user_id}}/on-call", f"{V1}/users/{{user_id}}/on-call"
ASSIGNMENTS = f"{V1}/admin/assignments"
CHANGES = [("PUT", ON_CALL, {"on_call": True, "backup": False}), ("PUT", OWN_ON_CALL, {"is_on_call": True}),
           ("POST", ASSIGNMENTS, {"clinician_id": str(uuid4()), "user_id": str(uuid4())}),
           ("DELETE", ASSIGNMENTS, {"clinician_id": str(uuid4()), "user_id": str(uuid4())})]
CHANGE_IDS = ["on-call", "old-on-call", "assignment", "end-of-assignment"]


def _send(world, method, path, body, headers=None):
    """A DELETE has its values in the query."""
    values = {"params": body} if method == "DELETE" else {"json": body}
    return world.client.request(method, path, headers=headers, **values)


def _for_some_roles_only(route) -> bool:
    return any(getattr(sub.call, "__qualname__", "").startswith("require_") and "roles" in sub.call.__qualname__
               for sub in route.dependant.dependencies)


def test_the_cases_here_are_all_the_audited_changes_that_need_a_role() -> None:
    routes = _running_routes()
    assert {key for key in AUDITED if key[0] != "GET" and _for_some_roles_only(routes[key])} == {
        (method, path) for method, path, _ in CHANGES}


@pytest.mark.parametrize(("roles", "mfa"), [(("clinician",), True), (("user",), True), (("admin",), False)],
                         ids=["clinician", "user", "admin-without-mfa"])
@pytest.mark.parametrize(("method", "path", "body"), CHANGES, ids=CHANGE_IDS)
async def test_a_refused_change_by_staff_leaves_one_denied_row_with_the_actor(world, method, path, body, roles, mfa) -> None:
    caller, clinician = str(uuid4()), str(uuid4())
    response = await _send(world, method, path.format(user_id=clinician), body, _token(*roles, sub=caller, mfa=mfa))
    assert response.status_code == 403
    [call] = world.spy.calls
    assert (call["event_type"], call["outcome"], call["action"], call["resource_type"], call["resource_id"]) == (
        E.PHI_WRITE, O.DENIED, f"{method} {path}", "clinician", None if path == ASSIGNMENTS else clinician)
    assert _who(call) == ("user", caller, None)  # the patient in the body is not the caller's to name
    assert call["details"] == {"method": method, "route": path, "status_code": 403}
    assert body.get("user_id", "no patient") not in repr(call)


@pytest.mark.parametrize(("method", "path", "body"), CHANGES, ids=CHANGE_IDS)
async def test_a_refused_change_through_a_service_names_both(world, method, path, body) -> None:
    person = str(uuid4())
    response = await _send(
        world, method, path.format(user_id=uuid4()), body, _through("orchestrator-service", sub=person))
    assert response.status_code == 403
    [call] = world.spy.calls
    assert _who(call) == ("service", "orchestrator-service", None)
    assert (call["details"]["via_service"], call["details"]["on_behalf_of"]) == ("orchestrator-service", person)


@pytest.mark.parametrize(("method", "path", "body"), CHANGES, ids=CHANGE_IDS)
async def test_a_change_without_a_token_or_of_nobody_has_no_row(world, method, path, body) -> None:
    where = path.format(user_id=uuid4())
    assert (await _send(world, method, where, body)).status_code == 401
    assert (await _send(world, method, where, body, _token("admin", sub=str(uuid4())))).status_code == 404
    assert world.spy.calls == []


async def test_a_refused_path_that_is_no_id_is_not_stored(world) -> None:
    response = await world.client.put(ON_CALL.format(user_id="zz-private"), json={"on_call": True, "backup": False},
                                      headers=_token("user", sub=str(uuid4())))
    assert response.status_code == 403
    assert [call["resource_id"] for call in world.spy.calls] == [None]


async def test_a_hanging_trail_holds_a_refused_change_back_for_a_second_at_most(world, monkeypatch) -> None:
    hold = asyncio.Event()
    begun = await _late(monkeypatch, hold=hold)
    started = time.monotonic()
    response = await world.client.post(ASSIGNMENTS, json=CHANGES[2][2], headers=_token("clinician", sub=str(uuid4())))
    assert response.status_code == 403 and time.monotonic() - started < 4 and len(begun) == 1
    hold.set()


# --- U5: a new account and its address -----------------------------------------------------------------------------------------------


def _registration(email: str = ADDRESS) -> dict[str, str]:
    return {"email": email, "password": PASSWORD, "display_name": "Zoe Audit"}


async def _registered(world) -> str:
    return str((await world.state.user_repository.get_by_email(ADDRESS)).user_id)


async def test_a_registration_leaves_one_row_with_the_new_account(world) -> None:
    assert (await world.client.post(REGISTER, json=_registration())).status_code == 202
    [call] = world.spy.calls
    uid = await _registered(world)
    assert (call["event_type"], call["outcome"], call["action"], call["details"]) == (
        E.SECURITY_EVENT, O.SUCCESS, f"POST {REGISTER}", {"reason_code": "account_created"})
    assert _who(call) == ("user", uid, uid)


async def test_a_registration_with_a_known_address_is_anonymous_and_names_nobody(world) -> None:
    owner = await seed_user(world.state, email=ADDRESS)
    assert (await world.client.post(REGISTER, json=_registration())).status_code == 202
    [call] = world.spy.calls
    assert (call["event_type"], call["outcome"], call["details"]) == (
        E.SECURITY_EVENT, O.DENIED, {"reason_code": "address_not_available"})
    assert _who(call) == ("user", "anonymous", None) and str(owner.user_id) not in repr(call)


async def test_a_registration_that_could_not_be_stored_is_an_error(world, monkeypatch) -> None:
    monkeypatch.setattr(world.state.user_repository, "save_with_preferences", _down)
    assert (await world.client.post(REGISTER, json=_registration())).status_code == 503
    [call] = world.spy.calls
    assert (call["outcome"], call["details"]) == (O.ERROR, {"reason_code": "registration_unavailable"})
    # The account that may be stored, although nobody confirmed it (WS-14.F6).
    assert _who(call) == ("user", call["actor_id"], call["actor_id"]) and UUID(call["actor_id"])


def _post(world, path: str, body: dict, send) -> asyncio.Task:
    """One POST as the server makes it, which hands its answer to ``send``."""
    raw = json.dumps(body).encode()

    async def receive():
        return {"type": "http.request", "body": raw, "more_body": False}

    headers = [(b"content-type", b"application/json"), (b"content-length", str(len(raw)).encode())]
    return asyncio.create_task(world.app(
        {"type": "http", "asgi": {"version": "3.0", "spec_version": "2.3"}, "http_version": "1.1", "method": "POST",
         "scheme": "https", "path": path, "raw_path": path.encode(), "query_string": b"", "root_path": "",
         "headers": headers, "client": ("127.0.0.1", 1), "server": ("test", 443)}, receive, send))


async def _answered_before(world, begun: list, hold: asyncio.Event, path: str, body: dict) -> tuple[int, int]:
    """The status of a POST, and how many rows were begun when its answer was out. The trail hangs until then."""
    status, count, out = [], [], asyncio.Event()

    async def send(message):
        if message["type"] == "http.response.start":
            status.append(message["status"])
        elif message["type"] == "http.response.body" and not message.get("more_body", False):
            count.append(len(begun))
            out.set()

    request = _post(world, path, body, send)
    async with asyncio.timeout(20):
        await out.wait()
        hold.set()
        await request
    return status[0], count[0]


@pytest.mark.parametrize("known", [False, True], ids=["new-address", "known-address"])
async def test_the_answer_to_a_registration_waits_for_no_row(world, monkeypatch, known) -> None:
    """A row that is written before the answer for one of the two would tell a stranger which it is (MVP-217)."""
    if known:
        await seed_user(world.state, email=ADDRESS)
    hold = asyncio.Event()
    begun = await _late(monkeypatch, hold=hold)
    assert await _answered_before(world, begun, hold, REGISTER, _registration()) == (202, 0)
    assert len(begun) == 1


@pytest.mark.parametrize("known", [False, True], ids=["new-address", "known-address"])
async def test_a_hanging_trail_holds_the_mail_back_for_a_second_at_most(world, monkeypatch, known) -> None:
    if known:
        await seed_user(world.state, email=ADDRESS)
    hold, mailed, rows_by_then = asyncio.Event(), [], []

    async def mail(*_args, **_kw):
        mailed.append(time.monotonic())
        rows_by_then.append(len(begun))
        return True

    for name in ("send_verification_email", "send_account_exists_email"):
        monkeypatch.setattr(world.svc, name, mail)
    begun = await _late(monkeypatch, hold=hold)
    started = time.monotonic()
    await world.client.post(REGISTER, json=_registration())
    assert len(mailed) == 1 and mailed[0] - started < 6
    assert rows_by_then == [1] and len(begun) == 1  # the row comes first, and once
    hold.set()


async def _link(world) -> tuple[str, str]:
    """An unverified account and the token of its link."""
    user = await seed_user(world.state, email=ADDRESS, verified=False)
    token = await world.state.account_token_repository.issue(user.user_id, "email_verification", timedelta(hours=1))
    world.spy.calls.clear()
    return str(user.user_id), token


async def test_a_verified_address_leaves_one_row_with_the_account_the_link_names(world) -> None:
    uid, token = await _link(world)
    assert (await world.client.post(VERIFY, json={"token": token})).status_code == 204
    [call] = world.spy.calls
    assert (call["event_type"], call["outcome"], call["action"], call["details"]) == (
        E.SECURITY_EVENT, O.SUCCESS, f"POST {VERIFY}", {"reason_code": "email_verified"})
    assert _who(call) == ("user", uid, uid) and token not in repr(call)


@pytest.mark.parametrize("case", ["unknown", "unknown-for-an-account", "used"])
async def test_a_refused_link_leaves_one_anonymous_denied_row(world, case) -> None:
    uid, token = await _link(world)
    body = {"token": "x" * 40}
    if case == "unknown-for-an-account":
        body["user_id"] = uid  # anybody can send this id, so the row must not name the account
    if case == "used":
        await world.client.post(VERIFY, json={"token": token})
        world.spy.calls.clear()
        body = {"token": token, "user_id": uid}
    assert (await world.client.post(VERIFY, json=body)).status_code == 400
    [call] = world.spy.calls
    assert (call["event_type"], call["outcome"], call["details"]) == (  # as a refused set-password or reset link
        E.AUTH_LOGIN_FAILED, O.DENIED, {"reason_code": "email_verification_refused"})
    assert _who(call) == ("user", "anonymous", None)
    assert uid not in repr(call) and body["token"] not in repr(call)


async def test_a_used_setup_link_leaves_a_row_with_its_account_and_a_refused_one_an_anonymous_row(world, monkeypatch) -> None:
    user = await seed_user(world.state, email=ADDRESS, role=UserRole.CLINICIAN)
    token = await world.state.account_token_repository.issue(user.user_id, "account_setup", timedelta(hours=72))
    world.spy.calls.clear()
    body = {"token": token, "new_password": PASSWORD}
    answers = [await world.client.post(SETUP, json=body) for _ in range(2)]
    monkeypatch.setattr(world.state.account_token_repository, "complete_account_setup", _down)
    answers.append(await world.client.post(SETUP, json=body))
    assert [answer.status_code for answer in answers] == [204, 400, 500]
    done, refused, failed = world.spy.calls
    assert (done["event_type"], done["outcome"], done["details"]) == (
        E.AUTH_PASSWORD_CHANGED, O.SUCCESS, {"reason_code": "account_setup"})
    assert _who(done) == ("user", str(user.user_id), str(user.user_id))
    assert (refused["event_type"], refused["outcome"], refused["details"]) == (
        E.AUTH_LOGIN_FAILED, O.DENIED, {"reason_code": "account_setup_refused"})
    assert _who(refused) == ("user", "anonymous", None)
    # The password may be set all the same: only the answer of the store was lost.
    assert (failed["event_type"], failed["outcome"], failed["details"]) == (
        E.AUTH_PASSWORD_CHANGED, O.ERROR, {"reason_code": "account_setup_unavailable"})
    assert _who(failed) == ("user", "anonymous", None)
    assert {call["action"] for call in world.spy.calls} == {f"POST {SETUP}"} and token not in repr(world.spy.calls)


@pytest.mark.parametrize("link", ["used", "refused"])
async def test_a_hanging_trail_holds_a_setup_link_back_for_a_second_at_most(world, monkeypatch, link) -> None:
    user = await seed_user(world.state, email=ADDRESS, role=UserRole.CLINICIAN)
    token = await world.state.account_token_repository.issue(user.user_id, "account_setup", timedelta(hours=72))

    async def hangs(*_args, **_kw):
        await asyncio.sleep(60)

    monkeypatch.setattr(audit_runtime, "audit", hangs)
    started = time.monotonic()
    answer = await world.client.post(SETUP, json={"token": token if link == "used" else "x" * 40, "new_password": PASSWORD})
    assert answer.status_code == (204 if link == "used" else 400) and time.monotonic() - started < 3


async def test_a_password_change_that_the_store_did_not_confirm_leaves_an_error_row(world, monkeypatch) -> None:
    """The new password may be stored, and the same request sent again only says that it is there already."""
    uid, headers = await _signed_in(world)
    monkeypatch.setattr(world.state.user_repository, "replace_password_hash", _down)
    answer = await world.client.post(f"{ME}/password", headers=headers,
                                     json={"current_password": PASSWORD, "new_password": "Other-Horse-5"})
    assert answer.status_code == 400
    [call] = world.spy.calls
    assert (call["event_type"], call["outcome"], call["action"], call["details"]["reason_code"]) == (
        E.AUTH_PASSWORD_CHANGED, O.ERROR, f"POST {ME}/password", "password_change_unavailable")
    assert _who(call) == ("user", uid, uid)


@pytest.mark.parametrize("fails", ["the store", "the event"])
async def test_a_verification_that_failed_is_an_error_that_names_an_account_only_when_it_was_verified(
    world, monkeypatch, fails,
) -> None:
    uid, token = await _link(world)
    if fails == "the store":
        monkeypatch.setattr(world.state.account_token_repository, "complete_email_verification", _down)
    else:
        world.svc._event_publisher = SimpleNamespace(publish_email_verified=_down)
    assert (await world.client.post(VERIFY, json={"token": token, "user_id": uid})).status_code == 503
    [call] = world.spy.calls
    assert (call["outcome"], call["details"]) == (O.ERROR, {"reason_code": "email_verification_unavailable"})
    named = uid if fails == "the event" else None
    assert _who(call) == ("user", named or "anonymous", named)


async def test_the_answer_to_a_verified_link_waits_for_no_row(world, monkeypatch) -> None:
    _, token = await _link(world)
    hold = asyncio.Event()
    begun = await _late(monkeypatch, hold=hold)
    assert await _answered_before(world, begun, hold, VERIFY, {"token": token}) == (204, 0)
    assert len(begun) == 1


async def test_a_hanging_trail_holds_a_refused_link_back_for_a_second_at_most(world, monkeypatch) -> None:
    hold = asyncio.Event()
    await _late(monkeypatch, hold=hold)
    started = time.monotonic()
    assert (await world.client.post(VERIFY, json={"token": "x" * 40})).status_code == 400
    assert time.monotonic() - started < 4
    hold.set()


# --- The answer of an account change that never gets out ------------------------------------------------------------------------------


@pytest.mark.parametrize("ends", ["cancelled", "connection lost"])
@pytest.mark.parametrize("case", ["new-address", "known-address", "verified"])
async def test_an_account_change_whose_answer_is_not_sent_leaves_its_row_all_the_same(world, case, ends) -> None:
    """The change is stored by then, and a response that fails never comes to its background work."""
    sending = asyncio.Event()
    path, body, uid = REGISTER, _registration(), None
    if case == "known-address":
        await seed_user(world.state, email=ADDRESS)
    if case == "verified":
        uid, token = await _link(world)
        path, body = VERIFY, {"token": token}

    async def send(_message):
        if ends == "connection lost":
            raise OSError("synthetic")
        sending.set()
        await asyncio.Event().wait()

    request = _post(world, path, body, send)
    if ends == "cancelled":
        async with asyncio.timeout(20):
            await sending.wait()
        request.cancel()
    with pytest.raises(asyncio.CancelledError if ends == "cancelled" else OSError):
        await request
    [call] = world.spy.calls
    uid = await _registered(world) if case == "new-address" else uid
    reason = {"new-address": "account_created", "known-address": "address_not_available", "verified": "email_verified"}[case]
    assert (call["event_type"], call["details"]) == (E.SECURITY_EVENT, {"reason_code": reason})
    assert _who(call) == ("user", uid or "anonymous", uid)
