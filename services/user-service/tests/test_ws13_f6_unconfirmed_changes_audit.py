"""WS-13.F6: a change that may be stored without an answer, an account that Google made, and a care team that was refused
or could not be read are in the audit trail."""
from __future__ import annotations

import asyncio
import contextlib
import io
import time
from types import SimpleNamespace
from typing import Any
from urllib.parse import parse_qs, urlsplit
from uuid import UUID, uuid4

import asyncpg
import httpx
import jwt
import pytest
from identity_testkit import (
    PASSWORD,
    SECRET,
    bearer,
    build_identity_app,
    client_for,
    enable_google_oauth,
    google_round_trip,
    install_audit_spy,
    login,
    seed_user,
)
from structlog.testing import capture_logs

from scripts import provision_clinician as cli
from solace_security import audit_runtime
from solace_security import middleware as mw
from solace_security.audit import AuditEventType as E
from solace_security.audit import AuditOutcome as O
from solace_security.auth import AuthSettings, InMemoryTokenBlacklist, JWTManager
from solace_security.service_auth import ServiceAuthSettings, ServiceTokenManager
from src.api import router as api_router
from src.domain.value_objects import AccountStatus, UserRole
from src.infrastructure.oauth_account_repository import OAuthSubjectAlreadyLinked
from src.infrastructure.oauth_google import GoogleIdentity
from src.infrastructure.repository import EntityNotFoundError
from src.internal_api import internal_router

V1 = "/api/v1"
CONSENT, ASSIGN = f"{V1}/users/me/consent", f"{V1}/admin/assignments"
CARE_TEAM = f"{V1}/internal/users/{{user_id}}/care-team"
CALLBACK, LINK = f"GET {V1}/auth/oauth/google/callback", f"POST {V1}/auth/oauth/google/link"
SECRET_TEXT = "synthetic text of the store"


@pytest.fixture
async def world(monkeypatch):
    manager = JWTManager(AuthSettings(secret_key=SECRET), token_blacklist=InMemoryTokenBlacklist())
    monkeypatch.setattr(mw, "_get_jwt_manager", lambda: manager)
    spy = install_audit_spy(monkeypatch)
    app, state = build_identity_app()
    app.include_router(api_router, prefix=V1)
    app.include_router(internal_router, prefix=f"{V1}/internal")
    transport = httpx.ASGITransport(app=app, raise_app_exceptions=False)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        yield SimpleNamespace(app=app, state=state, users=state.user_repository, spy=spy, client=client)
    for call in spy.calls:
        assert audit_runtime.sanitize_details(call["details"]) == call["details"], call
        assert not any(text in repr(call) for text in ("@", "example.com", PASSWORD, SECRET_TEXT)), call


def _admin(sub: str) -> dict[str, str]:
    now = int(time.time())
    return bearer(jwt.encode({"sub": sub, "type": "access", "jti": str(uuid4()), "iat": now, "exp": now + 600,
                              "iss": "solace-ai", "aud": "solace-ai-api", "roles": ["admin"], "mfa": True,
                              "amr": ["pwd", "otp"]}, SECRET, algorithm="HS256"))


def _service(name: str) -> dict[str, str]:
    manager = ServiceTokenManager(AuthSettings(secret_key=SECRET), ServiceAuthSettings(service_name=name))
    return bearer(manager.create_service_token(name).token)


def _loses_the_answer(monkeypatch, store: Any, method: str) -> None:
    """The next call of ``method`` makes the change, and then the connection is lost: what an error at COMMIT leaves."""
    original = getattr(store, method)

    async def lost(*args: Any, **kwargs: Any) -> Any:
        monkeypatch.setattr(store, method, original)
        await original(*args, **kwargs)
        raise ConnectionError(SECRET_TEXT)

    monkeypatch.setattr(store, method, lost)


def _stalls_after_the_change(monkeypatch, store: Any, method: str) -> asyncio.Event:
    """``method`` makes the change, sets the event and does not return."""
    original, stored = getattr(store, method), asyncio.Event()

    async def stalls(*args: Any, **kwargs: Any) -> Any:
        await original(*args, **kwargs)
        stored.set()
        await asyncio.sleep(30)

    monkeypatch.setattr(store, method, stalls)
    return stored


async def _cancelled_once(stored: asyncio.Event, request: Any) -> None:
    task = asyncio.create_task(request)
    await asyncio.wait_for(stored.wait(), 10)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task


def _what(call: dict[str, Any]) -> tuple:
    return call["event_type"], call["outcome"], call["action"], call["details"].get("reason_code")


def _whose(call: dict[str, Any]) -> tuple:
    return call["actor_type"], call["actor_id"], call["subject_user_id"]


# --- The changes of an admin and of a patient -----------------------------------------------------------------------------


async def _change(world, name: str) -> SimpleNamespace:
    """One change: its request, the store call that makes it, a look at the store, and the row it leaves unconfirmed."""
    if name == "consent":
        user = await seed_user(world.state)
        headers = bearer((await login(world.client))["access_token"])
        world.spy.calls.clear()

        async def recorded() -> list:
            return [(r.consent_type.value, r.granted) for r in world.state.consent_repository._consents_by_id.values()]

        return SimpleNamespace(
            send=lambda: world.client.post(CONSENT, headers=headers, json={
                "consent_type": "crisis_contact", "granted": False, "version": "1.7"}),
            store=world.state.consent_repository, method="save", stored=recorded, is_stored=[("crisis_contact", False)],
            status=400, who=("user", str(user.user_id), str(user.user_id)), resource=("consent_record", None),
            what=(E.CONSENT_CHANGED, O.ERROR, f"POST {CONSENT}", "consent_unconfirmed"),
            details={"consent_type": "crisis_contact", "granted": False})
    admin, clinician = str(uuid4()), await seed_user(world.state, email="clin@example.com", role=UserRole.CLINICIAN)
    headers, clinician_id = _admin(admin), clinician.user_id
    if name == "assignment":
        patient = await seed_user(world.state)
        return SimpleNamespace(
            send=lambda: world.client.post(ASSIGN, headers=headers, json={
                "clinician_id": str(clinician_id), "user_id": str(patient.user_id)}),
            store=world.users, method="assign_patient_to_clinician",
            stored=lambda: world.users.is_patient_assigned_to_clinician(clinician_id, patient.user_id), is_stored=True,
            status=500, who=("user", admin, str(patient.user_id)), resource=("clinician", str(clinician_id)),
            what=(E.ADMIN_ASSIGNMENT_CHANGED, O.ERROR, f"POST {ASSIGN}", "assignment_unconfirmed"),
            details={"role": "clinician"})
    path, body, flags = {
        "on-call": (f"{V1}/users/{{user_id}}/on-call", {"is_on_call": True}, {"on_call": True, "backup": False}),
        "admin-on-call": (f"{V1}/admin/clinicians/{{user_id}}/on-call", {"on_call": True, "backup": True},
                          {"on_call": True, "backup": True}),
    }[name]

    async def on_call() -> bool:
        return (await world.users.get_by_id(clinician_id)).is_on_call

    return SimpleNamespace(
        send=lambda: world.client.put(path.format(user_id=clinician_id), headers=headers, json=body),
        store=world.users, method="set_on_call_flags", stored=on_call, is_stored=True, status=500,
        who=("user", admin, str(clinician_id)), resource=("clinician", str(clinician_id)),
        what=(E.ADMIN_ONCALL_CHANGED, O.ERROR, f"PUT {path}", "on_call_unconfirmed"), details=flags)


CHANGES = ["consent", "assignment", "on-call", "admin-on-call"]


def _is_the_row_of(change: SimpleNamespace, calls: list) -> None:
    [call] = calls
    assert _what(call) == change.what and _whose(call) == change.who
    assert (call["resource_type"], call["resource_id"]) == change.resource
    assert call["details"] == {**change.details, "reason_code": change.what[3]}


@pytest.mark.parametrize("name", CHANGES)
async def test_a_change_without_an_answer_leaves_one_error_row(world, monkeypatch, name) -> None:
    change = await _change(world, name)
    _loses_the_answer(monkeypatch, change.store, change.method)
    assert (await change.send()).status_code == change.status
    assert await change.stored() == change.is_stored
    _is_the_row_of(change, world.spy.calls)


@pytest.mark.parametrize("name", CHANGES)
async def test_a_request_that_is_cancelled_during_the_change_leaves_the_same_row(world, monkeypatch, name) -> None:
    change = await _change(world, name)
    stored = _stalls_after_the_change(monkeypatch, change.store, change.method)
    await _cancelled_once(stored, change.send())
    _is_the_row_of(change, world.spy.calls)


@pytest.mark.parametrize("name", CHANGES)
async def test_a_confirmed_change_still_has_its_one_row(world, name) -> None:
    change = await _change(world, name)
    assert (await change.send()).status_code < 300
    [call] = world.spy.calls
    assert (call["event_type"], call["outcome"]) == (change.what[0], O.SUCCESS) and _whose(call) == change.who
    assert "reason_code" not in call["details"]


@pytest.mark.parametrize("name", CHANGES)
async def test_a_trail_that_hangs_holds_the_error_back_a_second_at_most(world, monkeypatch, name) -> None:
    change = await _change(world, name)
    _loses_the_answer(monkeypatch, change.store, change.method)
    release, begun = asyncio.Event(), []

    async def hangs(event_type, **kwargs) -> None:
        begun.append(event_type)
        await release.wait()

    monkeypatch.setattr(audit_runtime, "audit", hangs)
    with capture_logs():  # to print the traceback of an unhandled error takes seconds on a busy machine
        started = time.monotonic()
        assert (await asyncio.wait_for(change.send(), 10)).status_code == change.status
    assert time.monotonic() - started < 4 and begun == [change.what[0]]
    release.set()


async def test_a_change_that_was_refused_or_never_begun_leaves_no_error_row(world) -> None:
    await seed_user(world.state)
    headers = bearer((await login(world.client))["access_token"])
    world.spy.calls.clear()
    for body in ({"consent_type": "privacy_policy", "granted": True, "version": "0.1"},
                 {"consent_type": "nonsense", "granted": True},
                 {"consent_type": "crisis_contact", "granted": False, "version": "zz-private"}):
        assert (await world.client.post(CONSENT, json=body, headers=headers)).status_code == 400
    admin = _admin(str(uuid4()))
    unknown = {"clinician_id": str(uuid4()), "user_id": str(uuid4())}
    assert (await world.client.post(ASSIGN, json=unknown, headers=admin)).status_code == 404
    path = f"{V1}/admin/clinicians/{uuid4()}/on-call"
    assert (await world.client.put(path, json={"on_call": True, "backup": False}, headers=admin)).status_code == 404
    assert world.spy.calls == []


# --- The operator command -------------------------------------------------------------------------------------------------


@pytest.fixture
def own_event_loop_policy():
    """``asyncio.run`` leaves the policy without a loop; other tests still need theirs."""
    policy = asyncio.get_event_loop_policy()
    asyncio.set_event_loop_policy(asyncio.DefaultEventLoopPolicy())
    yield
    asyncio.set_event_loop_policy(policy)


@pytest.fixture
def command(monkeypatch, own_event_loop_policy):
    monkeypatch.setenv("USER_SERVICE_FRONTEND_URL", "https://app.example.test")
    spy = install_audit_spy(monkeypatch)
    _, state = build_identity_app()
    patient = asyncio.run(seed_user(state))
    closed: list[int] = []

    async def factory():
        async def close() -> None:
            closed.append(len(spy.calls))
        return state.user_service, close

    def run() -> tuple[int, list[str], str]:
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = cli.main(["--email", "clin-a@example.com", "--display-name", "Dr Audit", "--phone", "+15555550150",
                             "--assign", str(patient.user_id)], service_factory=factory)
        return code, out.getvalue().splitlines(), err.getvalue().splitlines()[-1]

    return SimpleNamespace(run=run, users=state.user_repository, tokens=state.account_token_repository, spy=spy,
                           patient=str(patient.user_id), closed=closed)


def _is_assigned(command, clinician: str) -> bool:
    return asyncio.run(command.users.is_patient_assigned_to_clinician(UUID(clinician), UUID(command.patient)))


@pytest.mark.parametrize("ends", ["lost", "ctrl-c"])
def test_an_assignment_by_the_command_without_an_answer_leaves_one_error_row(command, monkeypatch, ends) -> None:
    if ends == "lost":
        _loses_the_answer(monkeypatch, command.users, "assign_patient_to_clinician")
    else:
        assign = command.users.assign_patient_to_clinician

        async def interrupted(*args: Any) -> None:
            await assign(*args)
            asyncio.current_task().cancel()
            await asyncio.sleep(0)

        monkeypatch.setattr(command.users, "assign_patient_to_clinician", interrupted)
    code, out, message = command.run()
    assert code == 1 and len(out) == 2 and "may exist" in message
    clinician = out[0].removeprefix("user_id=")
    assert _is_assigned(command, clinician)
    provisioned, assigned = command.spy.calls
    assert (provisioned["event_type"], provisioned["outcome"]) == (E.ADMIN_CLINICIAN_PROVISIONED, O.SUCCESS)
    assert _what(assigned) == (E.ADMIN_ASSIGNMENT_CHANGED, O.ERROR, "provision_clinician", "assignment_unconfirmed")
    assert _whose(assigned) == ("system", "provision_clinician_cli", command.patient)
    assert (assigned["resource_type"], assigned["resource_id"]) == ("clinician", clinician)
    assert command.closed == [2]  # both rows are written before the pool closes


def test_an_assignment_that_the_store_refused_leaves_no_row_and_no_doubt(command, monkeypatch) -> None:
    async def refused(*args: Any) -> bool:
        return False

    monkeypatch.setattr(command.users, "assign_patient_to_clinician", refused)
    code, _, message = command.run()
    assert code == 1 and "was not assigned" in message and "may exist" not in message
    assert command.spy.types() == [E.ADMIN_CLINICIAN_PROVISIONED]


@pytest.mark.parametrize("ends", ["lost", "ctrl-c"])
def test_an_account_that_the_command_left_behind_is_in_an_error_row(command, monkeypatch, ends) -> None:
    async def down(*args: Any, **kwargs: Any) -> None:
        raise ConnectionError(SECRET_TEXT)

    async def interrupted(*args: Any, **kwargs: Any) -> None:
        asyncio.current_task().cancel()
        await asyncio.sleep(0)

    monkeypatch.setattr(command.tokens, "issue", down if ends == "lost" else interrupted)
    monkeypatch.setattr(command.users, "delete", down)
    code, out, message = command.run()
    [left] = [u for u in asyncio.run(command.users.list_users()) if u.role is UserRole.CLINICIAN]
    assert (code, out) == (1, []) and str(left.user_id) in message
    [call] = command.spy.calls
    assert _what(call) == (E.ADMIN_CLINICIAN_PROVISIONED, O.ERROR, "provision_clinician", "account_left_behind")
    assert _whose(call) == ("system", "provision_clinician_cli", str(left.user_id))
    assert call["resource_id"] == str(left.user_id) and command.closed == [1]


@pytest.mark.parametrize("first", ["ctrl-c", "lost"])
def test_an_account_whose_removal_a_ctrl_c_ends_is_in_an_error_row(command, monkeypatch, first) -> None:
    """The run was interrupted already, or a store had failed and the first Ctrl-C meets the removal."""
    import signal

    async def down(*args: Any, **kwargs: Any) -> None:
        raise ConnectionError(SECRET_TEXT)

    async def ctrl_c(*args: Any, **kwargs: Any) -> None:
        asyncio.get_running_loop().call_soon(signal.raise_signal, signal.SIGINT)
        await asyncio.sleep(5)

    previous = signal.signal(signal.SIGINT, signal.default_int_handler)  # a background shell ignores SIGINT
    try:
        monkeypatch.setattr(command.tokens, "issue", ctrl_c if first == "ctrl-c" else down)
        monkeypatch.setattr(command.users, "delete", ctrl_c)
        code, out, message = command.run()
    finally:
        signal.signal(signal.SIGINT, previous)
    [left] = [u for u in asyncio.run(command.users.list_users()) if u.role is UserRole.CLINICIAN]
    assert (code, out) == (1, [])
    assert ("an account may exist" if first == "ctrl-c" else f"interrupted; account {left.user_id} may have been left") in message
    [call] = command.spy.calls
    assert _what(call) == (E.ADMIN_CLINICIAN_PROVISIONED, O.ERROR, "provision_clinician", "account_left_behind")
    assert _whose(call) == ("system", "provision_clinician_cli", str(left.user_id)) and command.closed == [1]


@pytest.mark.parametrize("error", [ConnectionError, asyncpg.InsufficientPrivilegeError])
def test_an_account_that_the_command_removed_again_needs_no_row(command, monkeypatch, error) -> None:
    async def down(*args: Any, **kwargs: Any) -> None:
        raise error(SECRET_TEXT)

    monkeypatch.setattr(command.tokens, "issue", down)
    assert command.run()[:2] == (1, []) and command.spy.calls == []
    assert [u for u in asyncio.run(command.users.list_users()) if u.role is UserRole.CLINICIAN] == []


@pytest.mark.parametrize("error", [ConnectionResetError, asyncpg.ConnectionDoesNotExistError, asyncpg.AdminShutdownError,
                                   asyncpg.CrashShutdownError, asyncpg.InterfaceError, TimeoutError])
def test_an_account_whose_insert_lands_after_its_removal_is_in_an_error_row(command, monkeypatch, error) -> None:
    """The line broke at the COMMIT, and the database finishes it only after the DELETE found nothing."""
    save, delete, waiting = command.users.save_with_preferences, command.users.delete, []

    async def cut_off(*args: Any, **kwargs: Any) -> None:
        waiting.append((args, kwargs))
        raise error(SECRET_TEXT)

    async def too_early(user_id: UUID) -> bool:
        removed = await delete(user_id)
        args, kwargs = waiting.pop()
        await save(*args, **kwargs)
        return removed

    monkeypatch.setattr(command.users, "save_with_preferences", cut_off)
    monkeypatch.setattr(command.users, "delete", too_early)
    code, out, message = command.run()
    [left] = [u for u in asyncio.run(command.users.list_users()) if u.role is UserRole.CLINICIAN]
    assert (code, out) == (1, []) and f"account {left.user_id} may have been left behind" in message
    [call] = command.spy.calls
    assert _what(call) == (E.ADMIN_CLINICIAN_PROVISIONED, O.ERROR, "provision_clinician", "account_left_behind")
    assert _whose(call) == ("system", "provision_clinician_cli", str(left.user_id)) and command.closed == [1]


@pytest.mark.parametrize("removal", ["finds nothing", "fails too"])
@pytest.mark.parametrize("error", [asyncpg.CheckViolationError, asyncpg.InsufficientPrivilegeError, asyncpg.UndefinedColumnError,
                                   asyncpg.QueryCanceledError, asyncpg.DataError])
def test_an_account_whose_insert_the_database_refused_is_not_named(command, monkeypatch, error, removal) -> None:
    """The refusal ended the transaction, so nothing can still arrive: a row would name an account that never was."""
    async def refused(*args: Any, **kwargs: Any) -> None:
        raise error(SECRET_TEXT)

    monkeypatch.setattr(command.users, "save_with_preferences", refused)
    if removal == "fails too":
        monkeypatch.setattr(command.users, "delete", refused)
    code, out, message = command.run()
    assert (code, out) == (1, []) and "no account was created" in message and command.spy.calls == []


def test_an_account_whose_insert_got_no_answer_and_that_was_removed_needs_no_row(command, monkeypatch) -> None:
    _loses_the_answer(monkeypatch, command.users, "save_with_preferences")
    code, out, message = command.run()
    assert (code, out) == (1, []) and "no account was created" in message and command.spy.calls == []
    assert [u for u in asyncio.run(command.users.list_users()) if u.role is UserRole.CLINICIAN] == []


def test_a_stored_account_that_is_gone_before_its_removal_needs_no_row(command, monkeypatch) -> None:
    """Its insert was confirmed, so nothing can still arrive."""
    async def removed_by_somebody(user_id: UUID, *args: Any) -> None:
        await command.users.delete(user_id)
        raise ConnectionError(SECRET_TEXT)

    monkeypatch.setattr(command.tokens, "issue", removed_by_somebody)
    code, out, message = command.run()
    assert (code, out) == (1, []) and "no account was created" in message and command.spy.calls == []


# --- An account that Google made, an address that Google confirmed --------------------------------------------------------


def _google(world, subject: str = "g-own", email: str = "owner@example.com") -> None:
    enable_google_oauth(world.state, identity=GoogleIdentity(provider_user_id=subject, email=email, email_verified=True))


def _query(response: httpx.Response) -> dict[str, str]:
    return {name: values[0] for name, values in parse_qs(urlsplit(response.headers["location"]).query).items()}


async def _callback(world) -> dict[str, str]:
    async with client_for(world.app) as client:  # its base URL is that of the state cookie
        return _query(await google_round_trip(client))


async def _account(world, email: str = "owner@example.com"):
    return await world.users.get_by_email(email)


def _security(outcome: O, action: str, reason_code: str) -> tuple:
    return E.SECURITY_EVENT, outcome, action, reason_code


REFUSED = (E.AUTH_LOGIN_FAILED, O.DENIED, CALLBACK, "oauth_failed")


async def test_a_first_google_sign_in_names_the_new_account_also_without_an_exchange(world) -> None:
    _google(world)
    assert set(await _callback(world)) == {"code"}
    account = str((await _account(world)).user_id)
    [call] = world.spy.calls
    assert _what(call) == _security(O.SUCCESS, CALLBACK, "account_created")
    assert _whose(call) == ("user", account, account)

    world.spy.calls.clear()  # the next sign-in makes no account
    assert set(await _callback(world)) == {"code"}
    assert world.spy.calls == []


async def test_a_code_that_could_not_be_stored_does_not_lose_the_new_account(world, monkeypatch) -> None:
    _google(world)

    async def down(*args: Any, **kwargs: Any) -> None:
        raise ConnectionError(SECRET_TEXT)

    monkeypatch.setattr(world.state.oauth_code_store, "put", down)
    assert await _callback(world) == {"error": "oauth_failed"}
    created, refused = world.spy.calls
    account = str((await _account(world)).user_id)
    assert _what(created) == _security(O.SUCCESS, CALLBACK, "account_created") and _whose(created)[2] == account
    assert _what(refused) == REFUSED and _whose(refused) == ("user", "anonymous", None)


async def test_the_row_of_a_new_account_does_not_hold_the_browser_up(world, monkeypatch) -> None:
    _google(world)
    release, begun = asyncio.Event(), []

    async def hangs(event_type, **kwargs) -> None:
        begun.append(event_type)
        await release.wait()

    monkeypatch.setattr(audit_runtime, "audit", hangs)
    started = time.monotonic()
    assert set(await asyncio.wait_for(_callback(world), 10)) == {"code"}
    assert time.monotonic() - started < 2 and begun == [E.SECURITY_EVENT]
    release.set()


async def test_a_google_account_whose_insert_got_no_answer_is_named_once_it_is_found(world, monkeypatch) -> None:
    _google(world)
    _loses_the_answer(monkeypatch, world.users, "save_with_preferences")
    assert set(await _callback(world)) == {"code"}
    account = str((await _account(world)).user_id)
    created, verified = world.spy.calls  # it is found as a linked account whose address waits for verification
    assert _what(created) == _security(O.SUCCESS, CALLBACK, "account_created") and _whose(created)[2] == account
    assert _what(verified) == _security(O.SUCCESS, CALLBACK, "email_verified") and _whose(verified)[2] == account


async def test_a_google_account_whose_insert_got_no_answer_is_an_error_row_when_nobody_can_look(
        world, monkeypatch) -> None:
    _google(world)
    stored: list[UUID] = []
    save, links = world.users.save_with_preferences, world.state.oauth_account_repository
    look = links.get_user_id

    async def lost(user, *args: Any, **kwargs: Any) -> None:
        stored.append((await save(user, *args, **kwargs)).user_id)
        raise ConnectionError(SECRET_TEXT)

    async def down_since(*args: Any) -> Any:
        if stored:
            raise ConnectionError(SECRET_TEXT)
        return await look(*args)

    monkeypatch.setattr(world.users, "save_with_preferences", lost)
    monkeypatch.setattr(links, "get_user_id", down_since)
    assert await _callback(world) == {"error": "oauth_failed"}
    unconfirmed, refused = world.spy.calls
    assert _what(unconfirmed) == _security(O.ERROR, CALLBACK, "registration_unavailable")
    assert _whose(unconfirmed) == ("user", str(stored[0]), str(stored[0])) and _what(refused) == REFUSED


async def test_a_google_account_is_named_also_when_the_request_is_cancelled_while_it_is_looked_for(
        world, monkeypatch) -> None:
    _google(world)
    _loses_the_answer(monkeypatch, world.users, "save_with_preferences")
    links, looking = world.state.oauth_account_repository, asyncio.Event()
    look = links.get_user_id

    async def slow(*args: Any) -> Any:
        if (found := await look(*args)) is not None:
            looking.set()
            await asyncio.sleep(30)
        return found

    monkeypatch.setattr(links, "get_user_id", slow)
    await _cancelled_once(looking, _callback(world))
    [call] = world.spy.calls
    assert _what(call) == _security(O.ERROR, CALLBACK, "registration_unavailable")
    assert _whose(call)[2] == str((await _account(world)).user_id)


async def test_a_failed_insert_is_not_called_the_account_that_another_sign_in_made(world, monkeypatch) -> None:
    _google(world)
    first = await seed_user(world.state, email="first@example.com")
    tried: list[UUID] = []

    async def beaten(user, *args: Any, **kwargs: Any) -> None:
        tried.append(user.user_id)
        await world.state.oauth_account_repository.link(first.user_id, "google", "g-own")
        raise ConnectionError(SECRET_TEXT)

    monkeypatch.setattr(world.users, "save_with_preferences", beaten)
    assert set(await _callback(world)) == {"code"}
    [call] = world.spy.calls
    assert _what(call) == _security(O.ERROR, CALLBACK, "registration_unavailable") and _whose(call)[2] == str(tried[0])


async def test_an_address_taken_at_the_same_moment_makes_no_account_and_no_row_of_one(world, monkeypatch) -> None:
    _google(world)
    save = world.users.save_with_preferences

    async def taken_first(user, *args: Any, **kwargs: Any) -> Any:
        await seed_user(world.state, email="owner@example.com")
        return await save(user, *args, **kwargs)

    monkeypatch.setattr(world.users, "save_with_preferences", taken_first)
    assert (await _callback(world))["error"] == "account_link_required"
    assert [_what(call) for call in world.spy.calls] == [(E.AUTH_LOGIN_FAILED, O.DENIED, CALLBACK, "account_link_required")]


async def _pending_owner(world):
    return await seed_user(world.state, email="owner@example.com", status=AccountStatus.PENDING_VERIFICATION, verified=False)


@pytest.mark.parametrize("answer", ["confirmed", "lost"])
async def test_an_address_that_google_confirms_for_an_account_has_the_row_of_verify_email(
        world, monkeypatch, answer) -> None:
    user = await _pending_owner(world)
    await world.state.oauth_account_repository.link(user.user_id, "google", "g-own")
    _google(world)
    if answer == "lost":
        _loses_the_answer(monkeypatch, world.users, "mark_email_verified")
    assert set(await _callback(world)) == ({"code"} if answer == "confirmed" else {"error"})
    assert (await _account(world)).email_verified
    call, *refused = world.spy.calls
    assert _what(call) == (_security(O.SUCCESS, CALLBACK, "email_verified") if answer == "confirmed"
                           else _security(O.ERROR, CALLBACK, "email_verification_unavailable"))
    assert _whose(call) == ("user", str(user.user_id), str(user.user_id))
    assert [_what(row) for row in refused] == ([] if answer == "confirmed" else [REFUSED])


@pytest.mark.parametrize("account", ["linked", "new"])
async def test_a_callback_that_is_cancelled_while_the_address_is_confirmed_leaves_an_error_row(
        world, monkeypatch, account) -> None:
    if account == "linked":
        user = await _pending_owner(world)
        await world.state.oauth_account_repository.link(user.user_id, "google", "g-own")
    _google(world)
    stored = _stalls_after_the_change(monkeypatch, world.users, "mark_email_verified")
    await _cancelled_once(stored, _callback(world))
    user = await _account(world)
    *created, call = world.spy.calls
    assert user.email_verified and _what(call) == _security(O.ERROR, CALLBACK, "email_verification_unavailable")
    assert [_what(row) for row in created] == (
        [] if account == "linked" else [_security(O.SUCCESS, CALLBACK, "account_created")])
    assert {_whose(row) for row in world.spy.calls} == {("user", str(user.user_id), str(user.user_id))}


@pytest.mark.parametrize("lands", [True, False])
@pytest.mark.parametrize("account", ["linked", "new"])
async def test_a_confirmation_by_the_callback_that_is_not_there_yet_has_its_row(world, monkeypatch, account, lands) -> None:
    """The database can finish the statement after the answer, and then no later sign-in would name the change."""
    if account == "linked":
        user = await _pending_owner(world)
        await world.state.oauth_account_repository.link(user.user_id, "google", "g-own")
    _google(world)
    mark = world.users.mark_email_verified

    async def cut_off(user_id: UUID) -> None:
        raise ConnectionError(SECRET_TEXT)

    monkeypatch.setattr(world.users, "mark_email_verified", cut_off)
    assert set(await _callback(world)) == {"error"}
    user = await _account(world)
    assert not user.email_verified
    created = [] if account == "linked" else [_security(O.SUCCESS, CALLBACK, "account_created")]
    assert [_what(call) for call in world.spy.calls] == [
        *created, _security(O.ERROR, CALLBACK, "email_verification_unavailable"), REFUSED]
    assert _whose(world.spy.calls[-2]) == ("user", str(user.user_id), str(user.user_id))

    monkeypatch.setattr(world.users, "mark_email_verified", mark)
    if lands:
        await mark(user.user_id)
    world.spy.calls.clear()
    assert set(await _callback(world)) == {"code"}
    assert [_what(call) for call in world.spy.calls] == (
        [] if lands else [_security(O.SUCCESS, CALLBACK, "email_verified")])


async def _link(world) -> httpx.Response:
    async with client_for(world.app) as client:
        code = _query(await google_round_trip(client))["link_code"]
        world.spy.calls.clear()
        return await client.post(f"{V1}/auth/oauth/google/link", json={"link_code": code, "password": PASSWORD})


@pytest.mark.parametrize("verified", [True, False])
async def test_a_link_that_verifies_the_address_says_so(world, verified) -> None:
    status = AccountStatus.ACTIVE if verified else AccountStatus.PENDING_VERIFICATION
    user = await seed_user(world.state, email="owner@example.com", verified=verified, status=status)
    _google(world)
    assert (await _link(world)).status_code == 200
    rows = [_what(call) for call in world.spy.calls]
    linked = (E.AUTH_OAUTH_LOGIN, O.SUCCESS, LINK, "account_linked")
    assert rows == ([linked] if verified else [_security(O.SUCCESS, LINK, "email_verified"), linked])
    assert {_whose(call) for call in world.spy.calls} == {("user", str(user.user_id), str(user.user_id))}


@pytest.mark.parametrize("stalls", ["link", "session", "row"])
async def test_a_link_that_is_cancelled_leaves_one_row_of_it(world, monkeypatch, stalls) -> None:
    user = await seed_user(world.state, email="owner@example.com")
    _google(world)
    links = world.state.oauth_account_repository
    if stalls == "link":
        stored = _stalls_after_the_change(monkeypatch, links, "link")
    elif stalls == "session":
        stored = _stalls_after_the_change(monkeypatch, world.state.session_manager, "create_session")
    else:  # the change is stored and its row is being written
        stored = asyncio.Event()

        async def slow(event_type, **kwargs) -> None:
            await world.spy(event_type, **kwargs)
            if event_type is E.AUTH_OAUTH_LOGIN:
                stored.set()
                await asyncio.sleep(0.2)

        monkeypatch.setattr(audit_runtime, "audit", slow)
    await _cancelled_once(stored, _link(world))
    assert await links.get_user_id("google", "g-own") == user.user_id
    outcome = {"link": O.ERROR, "session": O.PARTIAL, "row": O.SUCCESS}[stalls]
    assert [_what(call) for call in world.spy.calls] == [(E.AUTH_OAUTH_LOGIN, outcome, LINK, "account_linked")]
    assert _whose(world.spy.calls[0]) == ("user", str(user.user_id), str(user.user_id))


LINK_FAILED = (E.AUTH_LOGIN_FAILED, O.ERROR, LINK, "session_unavailable")  # of the sign-in, as after every 503


async def test_a_link_without_an_answer_leaves_the_error_row_of_a_cancelled_one(world, monkeypatch) -> None:
    user = await seed_user(world.state, email="owner@example.com")
    _google(world)
    links = world.state.oauth_account_repository
    _loses_the_answer(monkeypatch, links, "link")
    assert (await _link(world)).status_code == 503
    assert await links.get_user_id("google", "g-own") == user.user_id
    assert [_what(call) for call in world.spy.calls] == [(E.AUTH_OAUTH_LOGIN, O.ERROR, LINK, "account_linked"), LINK_FAILED]
    assert {_whose(call) for call in world.spy.calls} == {("user", str(user.user_id), str(user.user_id))}


@pytest.mark.parametrize("ends", ["lost", "cancelled"])
async def test_an_address_that_a_link_may_have_verified_has_the_error_row_of_verify_email(world, monkeypatch, ends) -> None:
    user = await _pending_owner(world)
    _google(world)
    if ends == "lost":
        _loses_the_answer(monkeypatch, world.users, "mark_email_verified")
        assert (await _link(world)).status_code == 503
    else:
        await _cancelled_once(_stalls_after_the_change(monkeypatch, world.users, "mark_email_verified"), _link(world))
    assert (await _account(world)).email_verified
    assert [_what(call) for call in world.spy.calls] == [
        _security(O.ERROR, LINK, "email_verification_unavailable"), (E.AUTH_OAUTH_LOGIN, O.PARTIAL, LINK, "account_linked"),
        *([LINK_FAILED] if ends == "lost" else [])]
    assert {_whose(call) for call in world.spy.calls} == {("user", str(user.user_id), str(user.user_id))}


async def _unanswered(world, monkeypatch, change: str) -> SimpleNamespace:
    """A link, or its confirmation of the address, that fails: the store of the change, the look at it, its rows."""
    linked = change == "link"
    await (seed_user(world.state, email="owner@example.com") if linked else _pending_owner(world))
    _google(world)
    partial = (E.AUTH_OAUTH_LOGIN, O.PARTIAL, LINK, "account_linked")
    return SimpleNamespace(
        store=world.state.oauth_account_repository if linked else world.users,
        method="link" if linked else "mark_email_verified", look="get_user_id" if linked else "get_by_id",
        doubt=(E.AUTH_OAUTH_LOGIN, O.ERROR, LINK, "account_linked") if linked
        else _security(O.ERROR, LINK, "email_verification_unavailable"),
        certain=[] if linked else [partial], table="oauth_accounts" if linked else "users")


def _after_the_change(monkeypatch, change: SimpleNamespace, then: Any) -> None:
    """The change is made and its answer is lost; the next look at it ends in ``then``."""
    make, look = getattr(change.store, change.method), getattr(change.store, change.look)
    made = []

    async def lost(*args: Any, **kwargs: Any) -> None:
        await make(*args, **kwargs)
        made.append(1)
        raise ConnectionError(SECRET_TEXT)

    async def looks(*args: Any) -> Any:
        return await (then() if made else look(*args))

    monkeypatch.setattr(change.store, change.method, lost)
    monkeypatch.setattr(change.store, change.look, looks)


@pytest.mark.parametrize("lands", [True, False])
@pytest.mark.parametrize("name", ["link", "address"])
async def test_a_change_that_a_second_look_does_not_find_is_in_the_row_of_the_sign_in(world, monkeypatch, name, lands) -> None:
    """No row of its own, as two cases of WS-08.14 ask. The database can make the change after the look, and no later
    sign-in names it, so the row of this one names the account and the store that did not answer."""
    change = await _unanswered(world, monkeypatch, name)
    make, look, late = getattr(change.store, change.method), getattr(change.store, change.look), []

    async def cut_off(*args: Any, **kwargs: Any) -> None:
        late.append((args, kwargs))
        raise ConnectionError(SECRET_TEXT)

    async def looks(*args: Any) -> Any:
        found = await look(*args)
        if lands and late:
            args, kwargs = late.pop()
            await make(*args, **kwargs)
        return found

    monkeypatch.setattr(change.store, change.method, cut_off)
    monkeypatch.setattr(change.store, change.look, looks)
    assert (await _link(world)).status_code == 503
    assert [_what(call) for call in world.spy.calls] == [*change.certain, LINK_FAILED]
    user, row = await _account(world), world.spy.calls[-1]
    assert _whose(row) == ("user", str(user.user_id), str(user.user_id)) and row["details"]["stores"] == change.table
    if name == "link":
        assert (await change.store.get_user_id("google", "g-own") == user.user_id) is lands
    else:
        assert user.email_verified is lands


@pytest.mark.parametrize("verified", [True, False])
async def test_a_link_without_a_session_blames_no_store_of_a_change(world, monkeypatch, verified) -> None:
    await (seed_user(world.state, email="owner@example.com") if verified else _pending_owner(world))
    _google(world)

    async def down(*args: Any, **kwargs: Any) -> None:
        raise ConnectionError(SECRET_TEXT)

    monkeypatch.setattr(world.state.session_manager, "create_session", down)
    assert (await _link(world)).status_code == 503
    assert [_what(call) for call in world.spy.calls] == [
        *([] if verified else [_security(O.SUCCESS, LINK, "email_verified")]),
        (E.AUTH_OAUTH_LOGIN, O.PARTIAL, LINK, "account_linked"), LINK_FAILED]
    assert not any("stores" in call["details"] for call in world.spy.calls)


@pytest.mark.parametrize("name", ["link", "address"])
@pytest.mark.parametrize("look", ["down", "hangs"])
async def test_a_second_look_without_an_answer_leaves_the_doubt_and_its_row(world, monkeypatch, name, look) -> None:
    change = await _unanswered(world, monkeypatch, name)

    async def fails() -> None:
        if look == "hangs":
            await asyncio.sleep(30)
        raise ConnectionError(SECRET_TEXT)

    _after_the_change(monkeypatch, change, fails)
    started = time.monotonic()
    assert (await _link(world)).status_code == 503 and time.monotonic() - started < 5
    assert [_what(call) for call in world.spy.calls] == [change.doubt, *change.certain, LINK_FAILED]


@pytest.mark.parametrize("name", ["link", "address"])
async def test_a_request_that_is_cancelled_during_the_second_look_leaves_the_row(world, monkeypatch, name) -> None:
    change, looking = await _unanswered(world, monkeypatch, name), asyncio.Event()

    async def slow() -> None:
        looking.set()
        await asyncio.sleep(0.4)

    _after_the_change(monkeypatch, change, slow)
    await _cancelled_once(looking, _link(world))
    assert [_what(call) for call in world.spy.calls] == [change.doubt, *change.certain]


@pytest.mark.parametrize("name", ["link", "address"])
async def test_a_cancelled_change_has_its_row_also_when_it_is_not_there_yet(world, monkeypatch, name) -> None:
    """The database can still be at it."""
    change, reached = await _unanswered(world, monkeypatch, name), asyncio.Event()

    async def is_at_it(*args: Any, **kwargs: Any) -> None:
        reached.set()
        await asyncio.sleep(30)

    monkeypatch.setattr(change.store, change.method, is_at_it)
    await _cancelled_once(reached, _link(world))
    assert [_what(call) for call in world.spy.calls] == [change.doubt, *change.certain]


async def test_an_account_that_ended_since_leaves_the_doubt_about_its_address(world, monkeypatch) -> None:
    change = await _unanswered(world, monkeypatch, "address")

    async def ended() -> None:
        return None

    _after_the_change(monkeypatch, change, ended)
    assert (await _link(world)).status_code == 503
    assert [_what(call) for call in world.spy.calls] == [change.doubt, *change.certain, LINK_FAILED]


@pytest.mark.parametrize("ends", ["answered", "cancelled"])
@pytest.mark.parametrize("reason", ["oauth_subject_linked", "account_unavailable"])
async def test_a_link_that_the_store_refused_leaves_the_row_of_the_refusal_only(world, monkeypatch, reason, ends) -> None:
    await seed_user(world.state, email="owner@example.com")
    _google(world)
    links, writing = world.state.oauth_account_repository, asyncio.Event()

    async def refuses(user_id: UUID, *args: Any, **kwargs: Any) -> None:
        raise OAuthSubjectAlreadyLinked if reason == "oauth_subject_linked" else EntityNotFoundError("User", user_id)

    async def slow(event_type, **kwargs) -> None:
        await world.spy(event_type, **kwargs)
        writing.set()
        await asyncio.sleep(0.2)

    monkeypatch.setattr(links, "link", refuses)
    if ends == "answered":
        assert (await _link(world)).status_code == (409 if reason == "oauth_subject_linked" else 401)
    else:
        async with client_for(world.app) as client:
            code = _query(await google_round_trip(client))["link_code"]
            world.spy.calls.clear()
            monkeypatch.setattr(audit_runtime, "audit", slow)
            await _cancelled_once(writing, client.post(
                f"{V1}/auth/oauth/google/link", json={"link_code": code, "password": PASSWORD}))
    assert await links.get_user_id("google", "g-own") is None
    assert [_what(call) for call in world.spy.calls] == [(E.AUTH_LOGIN_FAILED, O.DENIED, LINK, reason)]


async def test_an_account_that_ended_before_its_address_was_confirmed_has_no_row_of_a_verification(
        world, monkeypatch) -> None:
    await _pending_owner(world)
    _google(world)

    async def gone(user_id: UUID) -> None:
        await world.users.delete(user_id)
        raise EntityNotFoundError("User", user_id)

    monkeypatch.setattr(world.users, "mark_email_verified", gone)
    assert (await _link(world)).status_code == 401
    assert [_what(call) for call in world.spy.calls] == [
        (E.AUTH_LOGIN_FAILED, O.DENIED, LINK, "account_unavailable"), (E.AUTH_OAUTH_LOGIN, O.PARTIAL, LINK, "account_linked")]


# --- A change of an account that is cancelled in the middle ---------------------------------------------------------------


async def _account_change(world, name: str) -> SimpleNamespace:
    tokens = world.state.account_token_repository
    if name == "register":
        return SimpleNamespace(
            send=lambda: world.client.post(f"{V1}/auth/register", json={
                "email": "zoe@example.com", "password": PASSWORD, "display_name": "Zoe"}),
            store=world.users, method="save_with_preferences", what=(E.SECURITY_EVENT, "create_user"),
            whose=lambda: _account(world, "zoe@example.com"))
    if name == "google":
        _google(world)
        return SimpleNamespace(
            send=lambda: _callback(world), store=world.users, method="save_with_preferences",
            what=(E.SECURITY_EVENT, "create_user"), whose=lambda: _account(world))
    user = await seed_user(world.state)

    async def me():
        return user

    if name == "password":
        headers = bearer((await login(world.client))["access_token"])
        return SimpleNamespace(
            send=lambda: world.client.post(f"{V1}/users/me/password", headers=headers, json={
                "current_password": PASSWORD, "new_password": "Another-Horse-2"}),
            store=world.users, method="replace_password_hash", what=(E.AUTH_PASSWORD_CHANGED, "change_password"), whose=me)
    if name == "reset":
        assert (await world.client.post(f"{V1}/auth/password/forgot", json={"email": user.email})).status_code == 202
        [(_, token, _)] = world.state.reset_mailer.sent
        return SimpleNamespace(
            send=lambda: world.client.post(f"{V1}/auth/password/reset", json={
                "token": token, "new_password": "Another-Horse-2"}),
            store=world.state.password_reset_store, method="complete_reset",
            what=(E.AUTH_PASSWORD_RESET, f"POST {V1}/auth/password/reset"), whose=None)
    from datetime import timedelta

    purpose = "email_verification" if name == "verify" else "account_setup"
    token = await tokens.issue(user.user_id, purpose, timedelta(hours=1))
    if name == "verify":
        await world.users.overwrite(user.model_copy(update={"email_verified": False}))
        return SimpleNamespace(
            send=lambda: world.client.post(f"{V1}/auth/verify-email", json={
                "token": token, "user_id": str(user.user_id)}), store=tokens,
            method="complete_email_verification", what=(E.SECURITY_EVENT, "verify_email"), whose=None)
    await world.users.overwrite(user.model_copy(update={"role": UserRole.CLINICIAN}))
    return SimpleNamespace(
        send=lambda: world.client.post(f"{V1}/users/account-setup", json={"token": token, "new_password": "NewPassw0rd"}),
        store=tokens, method="complete_account_setup", what=(E.AUTH_PASSWORD_CHANGED, "complete_account_setup"), whose=None)


ACCOUNT_CHANGES = ["register", "google", "password", "reset", "verify", "setup"]


@pytest.mark.parametrize("name", ACCOUNT_CHANGES)
async def test_an_account_change_that_is_cancelled_leaves_one_error_row(world, monkeypatch, name) -> None:
    change = await _account_change(world, name)
    world.spy.calls.clear()
    stored = _stalls_after_the_change(monkeypatch, change.store, change.method)
    await _cancelled_once(stored, change.send())
    [call] = world.spy.calls
    assert _what(call) == (change.what[0], O.ERROR, change.what[1], "cancelled")
    if change.whose is None:  # only the link names the account; anybody can send a user_id with one
        assert _whose(call) == ("user", "anonymous", None)
    else:
        account = str((await change.whose()).user_id)
        assert _whose(call) == ("user", account, account) and call["resource_id"] == account


@pytest.mark.parametrize(("name", "store", "read"), [
    ("password", "password_service", "verify_password_async"), ("reset", "password_service", "hash_password_async"),
    ("verify", "user_repository", "get_by_id")])
async def test_a_request_that_is_cancelled_before_the_change_leaves_no_row(world, monkeypatch, name, store, read) -> None:
    change = await _account_change(world, name)
    world.spy.calls.clear()
    reached = _stalls_after_the_change(monkeypatch, getattr(world.state, store), read)
    await _cancelled_once(reached, change.send())
    assert world.spy.calls == []


# --- The care team ---------------------------------------------------------------------------------------------------------


async def _reads(world, user_id: Any, service: str = "notification-service") -> httpx.Response:
    return await world.client.get(CARE_TEAM.format(user_id=user_id), headers=_service(service))


def _is_a_read(call: dict[str, Any], outcome: O, status_code: int, service: str, patient: Any) -> None:
    assert (call["event_type"], call["outcome"], call["action"], call["resource_type"]) == (
        E.PHI_READ, outcome, f"GET {CARE_TEAM}", "care_team")
    assert _whose(call) == ("service", service, str(patient)) and call["details"] == {"status_code": status_code}


async def test_a_service_that_may_not_read_a_care_team_is_a_denied_row(world) -> None:
    patient = await seed_user(world.state)
    assert (await _reads(world, patient.user_id, "memory-service")).status_code == 403
    [call] = world.spy.calls
    _is_a_read(call, O.DENIED, 403, "memory-service", patient.user_id)


async def test_a_care_team_that_could_not_be_read_is_an_error_row(world, monkeypatch) -> None:
    patient = await seed_user(world.state)

    async def down(*args: Any) -> None:
        raise ConnectionError(SECRET_TEXT)

    monkeypatch.setattr(world.users, "list_care_team", down)
    assert (await _reads(world, patient.user_id)).status_code == 500
    [call] = world.spy.calls
    _is_a_read(call, O.ERROR, 500, "notification-service", patient.user_id)


async def test_a_care_team_that_is_cancelled_while_it_is_read_is_an_error_row(world, monkeypatch) -> None:
    patient = await seed_user(world.state)
    read = _stalls_after_the_change(monkeypatch, world.users, "list_care_team")
    await _cancelled_once(read, _reads(world, patient.user_id))
    [call] = world.spy.calls
    _is_a_read(call, O.ERROR, 500, "notification-service", patient.user_id)


@pytest.mark.parametrize("known", [True, False])
async def test_an_answered_care_team_still_has_its_one_row(world, known) -> None:
    patient = (await seed_user(world.state)).user_id if known else uuid4()
    assert (await _reads(world, patient)).status_code == (200 if known else 404)
    [call] = world.spy.calls
    _is_a_read(call, O.SUCCESS if known else O.DENIED, 200 if known else 404, "notification-service", patient)


async def test_a_row_that_is_cut_off_after_the_answer_is_not_written_twice(world, monkeypatch) -> None:
    patient, begun = await seed_user(world.state), asyncio.Event()

    async def slow(event_type, **kwargs) -> None:
        await world.spy(event_type, **kwargs)
        begun.set()
        await asyncio.sleep(30)

    monkeypatch.setattr(audit_runtime, "audit", slow)
    await _cancelled_once(begun, _reads(world, patient.user_id))
    assert [call["outcome"] for call in world.spy.calls] == [O.SUCCESS]


async def test_an_answer_that_could_not_be_sent_is_a_row_too(world) -> None:
    """The background work of an answer does not run then, and the patient's record was read."""
    patient = await seed_user(world.state)

    async def receive():
        return {"type": "http.request", "body": b"", "more_body": False}

    async def send(message) -> None:
        raise OSError("synthetic")

    path = CARE_TEAM.format(user_id=patient.user_id)
    headers = [(k.lower().encode(), v.encode()) for k, v in _service("notification-service").items()]
    scope = {"type": "http", "asgi": {"version": "3.0", "spec_version": "2.3"}, "http_version": "1.1", "method": "GET",
             "scheme": "http", "path": path, "raw_path": path.encode(), "query_string": b"", "root_path": "",
             "headers": headers, "client": ("127.0.0.1", 1), "server": ("test", 80)}
    with pytest.raises(BaseException):  # noqa: B017 - only the row counts here
        await world.app(scope, receive, send)
    [call] = world.spy.calls
    _is_a_read(call, O.ERROR, 500, "notification-service", patient.user_id)


async def test_a_care_team_request_that_names_no_patient_or_no_caller_leaves_no_row(world) -> None:
    assert (await _reads(world, "zz-private")).status_code == 422
    assert (await world.client.get(CARE_TEAM.format(user_id=uuid4()))).status_code == 401
    assert (await world.client.get(f"{V1}/internal/clinicians/on-call",
                                   headers=_service("memory-service"))).status_code == 403  # no patient either
    assert world.spy.calls == []
