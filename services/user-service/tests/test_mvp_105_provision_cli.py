"""MVP-105: only an operator CLI creates clinicians and admins; it prints exactly the id and a one-time setup link."""
from __future__ import annotations

import asyncio
import contextlib
import io
import json
import os
import re
import signal
import subprocess
import sys
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from urllib.parse import parse_qs, urlsplit
from uuid import UUID, uuid4

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from fixtures import (
    InMemoryAccountTokenRepository,
    InMemoryUserPreferencesRepository,
    InMemoryUserRepository,
)

from scripts import provision_clinician as cli
from solace_common.request_context import get_current_user_id
from solace_infrastructure.database import ConnectionPoolManager
from src.api import router as api_router
from src.domain.service import UserService
from src.domain.value_objects import AccountStatus, UserRole
from src.infrastructure.password_service import PasswordConfig, PasswordService

EMAIL, PHONE = "clin-1@test.invalid", "+15555550100"
REQUIRED = ("--email", EMAIL, "--display-name", "Dr One", "--phone", PHONE)


@pytest.fixture(autouse=True)
def _own_event_loop_policy():
    """``asyncio.run`` (here and in the CLI) leaves the policy without a loop; other suites' tests still need theirs."""
    policy = asyncio.get_event_loop_policy()
    asyncio.set_event_loop_policy(asyncio.DefaultEventLoopPolicy())
    yield
    asyncio.set_event_loop_policy(policy)


@pytest.fixture
def env(monkeypatch):
    monkeypatch.setenv("USER_SERVICE_FRONTEND_URL", "https://app.example.test")
    clock = SimpleNamespace(now=datetime.now(UTC))
    users, tokens = InMemoryUserRepository(), InMemoryAccountTokenRepository(now=lambda: clock.now)
    svc = UserService(user_repository=users, preferences_repository=InMemoryUserPreferencesRepository(),
                      account_token_repository=tokens, password_service=PasswordService(PasswordConfig()))

    async def factory():
        async def _close() -> None:
            return None
        return svc, _close

    return SimpleNamespace(users=users, tokens=tokens, svc=svc, factory=factory, clock=clock)


def _run_all(env, *argv) -> tuple[int, list[str], list[str]]:
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        rc = cli.main(list(argv), service_factory=env.factory)
    return rc, out.getvalue().splitlines(), err.getvalue().splitlines()


def _run(env, *argv) -> tuple[int, list[str]]:
    rc, out, _ = _run_all(env, *argv)
    return rc, out


def _user(env, line: str):
    return asyncio.run(env.users.get_by_id(UUID(line.removeprefix("user_id="))))


def _token(line: str) -> str:
    return parse_qs(urlsplit(line.removeprefix("set_password_url=")).query)["token"][0]


def _client(env) -> TestClient:
    app = FastAPI()
    app.include_router(api_router, prefix="/api/v1")
    app.state.service = SimpleNamespace(user_service=env.svc, password_service=PasswordService(PasswordConfig()))
    return TestClient(app)


def _setup(client: TestClient, token: str, password: str = "NewPassw0rd"):
    return client.post("/api/v1/users/account-setup", json={"token": token, "new_password": password})


def _is_password(user, password: str) -> bool:
    return PasswordService(PasswordConfig()).verify_password(password, user.password_hash).is_valid


def test_mvp_105_cli_creates_a_verified_on_call_clinician(env) -> None:
    rc, lines = _run(env, "--email", "clin-1@test.invalid", "--display-name", "Dr One", "--phone", "+15555550100",
                     "--on-call", "--backup")
    assert rc == 0 and len(lines) == 2
    assert re.fullmatch(r"user_id=[0-9a-f-]{36}", lines[0])
    assert lines[1].startswith("set_password_url=https://app.example.test/set-password?token=")
    user = asyncio.run(env.users.get_by_id(UUID(lines[0].split("=", 1)[1])))
    assert (user.role, user.status, user.email_verified, user.is_on_call, user.phone_number) == (
        UserRole.CLINICIAN, AccountStatus.ACTIVE, True, True, "+15555550100")
    assert [c.is_backup for c in asyncio.run(env.svc.get_on_call_roster())] == [True]
    assert PasswordService(PasswordConfig()).verify_password("guess", user.password_hash).is_valid is False


@pytest.mark.parametrize("argv,code", [
    (["--email", "a@test.invalid", "--display-name", "A", "--phone", "5555550100"], 2),
    (["--email", "a@test.invalid", "--display-name", "A", "--phone", "+15555550100", "--role", "ADMIN", "--on-call"], 2),
    (["--email", "a@test.invalid", "--display-name", "A", "--phone", "+15555550100", "--role", "USER"], 2),
])
def test_mvp_105_cli_rejects_bad_input_without_output(env, argv, code) -> None:
    rc, lines = _run(env, *argv)
    assert rc == code and lines == []


def test_mvp_105_cli_refuses_an_existing_email_and_assigns_patients(env) -> None:
    patient = asyncio.run(env.svc.create_user(email="pat@test.invalid", password_hash="h", display_name="Pat")).user
    rc, lines = _run(env, "--email", "clin-2@test.invalid", "--display-name", "Dr Two", "--phone", "+15555550101",
                     "--assign", str(patient.user_id))
    clinician_id = UUID(lines[0].split("=", 1)[1])
    assert rc == 0 and asyncio.run(env.users.is_patient_assigned_to_clinician(clinician_id, patient.user_id))
    rc, lines = _run(env, "--email", "clin-2@test.invalid", "--display-name", "Dr Two", "--phone", "+15555550101")
    assert rc == 3 and lines == []


def test_mvp_105_setup_link_sets_a_password_once(env) -> None:
    _, lines = _run(env, "--email", "clin-3@test.invalid", "--display-name", "Dr Three", "--phone", "+15555550102")
    token = parse_qs(urlsplit(lines[1].split("=", 1)[1]).query)["token"][0]
    client = _client(env)
    first = client.post("/api/v1/users/account-setup", json={"token": token, "new_password": "NewPassw0rd"})
    again = client.post("/api/v1/users/account-setup", json={"token": token, "new_password": "NewPassw0rd"})
    assert (first.status_code, again.status_code) == (204, 400)
    assert again.json()["detail"]["code"] == "INVALID_TOKEN"
    user = asyncio.run(env.users.get_by_id(UUID(lines[0].split("=", 1)[1])))
    assert PasswordService(PasswordConfig()).verify_password("NewPassw0rd", user.password_hash).is_valid is True


# --- Beyond the brief's block: input handling ---


@pytest.mark.parametrize("argv", [
    ("--email", EMAIL, "--display-name", "Dr One", "--phone", "555-555-0100"),
    ("--email", EMAIL, "--display-name", "Dr One", "--phone", PHONE + "\n"),
    ("--email", "secret-address", "--display-name", "Dr One", "--phone", PHONE),
    ("--email", EMAIL, "--display-name", "Dr\nOne", "--phone", PHONE),
    ("--email", EMAIL, "--display-name", "  ", "--phone", PHONE),
    ("--email", EMAIL, "--display-name", "Dr One"),
    (*REQUIRED, "--role", EMAIL),
    (*REQUIRED, "--assign", EMAIL),
    (*REQUIRED, f"--on-call={EMAIL}"),
    (*REQUIRED, "leftover@test.invalid"),
    (*REQUIRED, "--role", "admin", "--backup"),
    (*REQUIRED, "--role", "Admin", "--assign", str(uuid4())),
    (*REQUIRED, "--assign", str(uuid4())),
], ids=["phone", "phone-newline", "email", "name-newline", "name-blank", "missing", "role", "assign", "flag-value",
        "leftover", "admin-backup", "admin-assign", "assign-unknown"])
def test_mvp_105_a_usage_error_is_one_stderr_line_that_echoes_no_input(env, argv) -> None:
    rc, out, err = _run_all(env, *argv)
    assert (rc, out, len(err)) == (2, [], 1)
    for private in (EMAIL, PHONE, "555-555-0100", "secret-address", "leftover", "Dr"):
        assert private not in err[0]
    assert asyncio.run(env.users.count()) == 0


def test_mvp_105_backup_without_on_call_is_refused_because_it_would_cover_nobody(env) -> None:
    rc, out, err = _run_all(env, *REQUIRED, "--backup")
    assert (rc, out) == (2, []) and "--on-call" in err[0]
    assert asyncio.run(env.users.count()) == 0


def test_mvp_105_role_is_case_insensitive_and_an_admin_is_not_on_call(env) -> None:
    rc, lines = _run(env, *REQUIRED, "--role", "admin")
    user = _user(env, lines[0])
    assert (rc, user.role, user.status, user.is_on_call) == (0, UserRole.ADMIN, AccountStatus.ACTIVE, False)
    assert asyncio.run(env.svc.get_on_call_roster()) == []


def test_mvp_105_stray_prints_never_reach_stdout(env) -> None:
    async def noisy():
        print("a library banner")
        return await env.factory()

    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        rc = cli.main(list(REQUIRED), service_factory=noisy)
    assert rc == 0 and [line.split("=")[0] for line in out.getvalue().splitlines()] == ["user_id", "set_password_url"]


@pytest.mark.parametrize("variable", ["ENVIRONMENT", "USER_SERVICE_ENV"])
def test_mvp_105_strict_refuses_a_local_link_base_before_anything_is_created(env, monkeypatch, variable) -> None:
    monkeypatch.setenv("USER_SERVICE_FRONTEND_URL", "http://localhost:3000")
    monkeypatch.setenv(variable, "production")
    rc, out, err = _run_all(env, *REQUIRED)
    assert (rc, out) == (1, []) and "USER_SERVICE_FRONTEND_URL" in err[-1] and "localhost:3000" not in err[-1]
    assert asyncio.run(env.users.count()) == 0


# --- Beyond the brief's block: failures part-way ---


@pytest.mark.parametrize("step", ["issue", "set_on_call_flags"])
def test_mvp_105_a_failure_after_the_insert_leaves_no_account_so_the_command_can_be_rerun(env, monkeypatch, step) -> None:
    async def broken(*args, **kwargs):
        raise RuntimeError(f"store down {EMAIL}")

    with monkeypatch.context() as patch:
        patch.setattr(env.tokens if step == "issue" else env.users, step, broken)
        rc, out, err = _run_all(env, *REQUIRED, "--on-call")
    assert (rc, out) == (1, []) and EMAIL not in "".join(err)
    assert asyncio.run(env.users.count()) == 0 and asyncio.run(env.svc.get_on_call_roster()) == []
    assert _run(env, *REQUIRED, "--on-call")[0] == 0


def test_mvp_105_an_account_that_could_not_be_removed_is_named_by_id(env, monkeypatch) -> None:
    async def broken(*args, **kwargs):
        raise RuntimeError("store down")

    monkeypatch.setattr(env.tokens, "issue", broken)
    monkeypatch.setattr(env.users, "delete", broken)
    rc, out, err = _run_all(env, *REQUIRED, "--on-call")
    (left,) = asyncio.run(env.users.list_users())
    assert (rc, out) == (1, []) and str(left.user_id) in err[-1]
    assert asyncio.run(env.svc.get_on_call_roster()) == []  # never on call without a usable link


def test_mvp_105_a_failed_assignment_still_hands_over_the_link(env, monkeypatch) -> None:
    patient = asyncio.run(env.svc.create_user(email="pat@test.invalid", password_hash="h", display_name="Pat")).user

    async def broken(*args, **kwargs):
        raise RuntimeError("store down")

    monkeypatch.setattr(env.users, "assign_patient_to_clinician", broken)
    rc, out, err = _run_all(env, *REQUIRED, "--assign", str(patient.user_id))
    assert rc == 1 and "not assigned" in err[-1]
    assert _setup(_client(env), _token(out[1])).status_code == 204  # the account exists, so its only link is not lost


# --- Beyond the brief's block: an interrupted run (Ctrl-C cancels the main task) ---


def _interrupted_once(monkeypatch, target, name: str, *, after: bool = False) -> None:
    """Make the next call of ``name`` end as Ctrl-C ends it; with ``after``, once its work is done."""
    original = getattr(target, name)

    async def interrupted(*args, **kwargs):
        monkeypatch.setattr(target, name, original)
        if after:
            await original(*args, **kwargs)
        asyncio.current_task().cancel()
        await asyncio.sleep(0)

    monkeypatch.setattr(target, name, interrupted)


@pytest.mark.parametrize("step,after", [
    ("save_with_preferences", False), ("save_with_preferences", True), ("issue", False), ("issue", True),
    ("set_on_call_flags", False), ("set_on_call_flags", True),
])
def test_mvp_105_an_interrupted_run_leaves_no_account_and_says_so(env, monkeypatch, step, after) -> None:
    _interrupted_once(monkeypatch, env.tokens if step == "issue" else env.users, step, after=after)
    rc, out, err = _run_all(env, *REQUIRED, "--on-call")
    assert (rc, out) == (1, [])
    assert err[-1] == "provision_clinician: interrupted; no account was created"
    assert asyncio.run(env.users.count()) == 0 and asyncio.run(env.svc.get_on_call_roster()) == []
    assert _run(env, *REQUIRED, "--on-call")[0] == 0


def test_mvp_105_an_interrupted_run_names_an_account_it_could_not_remove(env, monkeypatch) -> None:
    async def broken(*args, **kwargs):
        raise RuntimeError("store down")

    _interrupted_once(monkeypatch, env.tokens, "issue")
    monkeypatch.setattr(env.users, "delete", broken)
    rc, out, err = _run_all(env, *REQUIRED)
    (left,) = asyncio.run(env.users.list_users())
    assert (rc, out) == (1, []) and "interrupted" in err[-1] and str(left.user_id) in err[-1]


def test_mvp_105_a_second_ctrl_c_abandons_the_removal_before_the_pool_closes_and_says_so(env, monkeypatch) -> None:
    events: list[str] = []

    async def ctrl_c_while_waiting(*args, **kwargs):
        asyncio.get_running_loop().call_soon(signal.raise_signal, signal.SIGINT)
        await asyncio.sleep(5)

    async def interrupted_removal(*args, **kwargs):
        try:
            await ctrl_c_while_waiting()
        finally:
            await asyncio.sleep(0)  # the rollback still needs its connection
            events.append("removal ended")

    async def factory():
        async def close() -> None:
            events.append("pool closed")
        return env.svc, close

    previous = signal.signal(signal.SIGINT, signal.default_int_handler)  # a background shell ignores SIGINT
    try:
        with monkeypatch.context() as patch:
            patch.setattr(env.tokens, "issue", ctrl_c_while_waiting)
            patch.setattr(env.users, "delete", interrupted_removal)
            patch.setattr(env, "factory", factory)
            rc, out, err = _run_all(env, *REQUIRED, "--on-call")
    finally:
        signal.signal(signal.SIGINT, previous)
    assert (rc, out) == (1, [])
    assert err[-1] == ("provision_clinician: interrupted; an account may exist: rerun, "
                       "and see the runbook if it exits 3")
    assert events == ["removal ended", "pool closed"]
    assert _run(env, *REQUIRED, "--on-call")[0] == 3  # the account is still there, as the runbook says


def test_mvp_105_a_run_interrupted_before_the_insert_ends_in_one_plain_line(env) -> None:
    async def interrupted():
        raise KeyboardInterrupt

    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        rc = cli.main(list(REQUIRED), service_factory=interrupted)
    assert (rc, out.getvalue()) == (1, "")
    assert err.getvalue().splitlines()[-1].startswith("provision_clinician: interrupted")


@pytest.mark.parametrize("where", ["assign", "close"])
def test_mvp_105_a_run_interrupted_after_the_account_is_complete_still_prints_its_link(env, monkeypatch, where) -> None:
    patient = asyncio.run(env.svc.create_user(email="pat@test.invalid", password_hash="h", display_name="Pat")).user

    async def factory():
        async def close() -> None:
            if where == "close":
                asyncio.current_task().cancel()
                await asyncio.sleep(0)
        return env.svc, close

    if where == "assign":
        _interrupted_once(monkeypatch, env.users, "assign_patient_to_clinician")
    monkeypatch.setattr(env, "factory", factory)
    rc, out, err = _run_all(env, *REQUIRED, "--assign", str(patient.user_id))
    assert rc == (1 if where == "assign" else 0) and len(out) == 2
    assert where == "close" or "not assigned" in err[-1]
    assert _setup(_client(env), _token(out[1])).status_code == 204


def test_mvp_105_an_insert_that_failed_after_it_was_stored_is_removed_too(env, monkeypatch) -> None:
    save = env.users.save_with_preferences

    async def lost_reply(*args, **kwargs):
        await save(*args, **kwargs)
        raise RuntimeError("connection lost on commit")

    with monkeypatch.context() as patch:
        patch.setattr(env.users, "save_with_preferences", lost_reply)
        assert _run(env, *REQUIRED) == (1, [])
    assert asyncio.run(env.users.count()) == 0


# --- Beyond the brief's block: the operator's shell ---

_LOGGING_RUN = """
import asyncio, logging, sys
import structlog
from scripts import provision_clinician as cli

EMAIL, PHONE = sys.argv[1], "555-555-0100"

async def factory():
    structlog.get_logger("app").error("structlog_event", detail=f"no route to {EMAIL} {PHONE}")
    logging.getLogger("asyncpg").error("stdlib_event no route to %s %s", EMAIL, PHONE)
    raise RuntimeError(EMAIL)

raise SystemExit(cli.main(["--email", EMAIL, "--display-name", "Dr One", "--phone", "+15555550100"],
                          service_factory=factory, configure_logging=True))
"""


def test_mvp_105_logs_go_to_stderr_through_the_phi_sanitizer() -> None:
    """In its own process: the logging set-up is global."""
    service = Path(__file__).resolve().parents[1]
    repo = service.parents[1]
    env = {**os.environ, "PYTHONPATH": os.pathsep.join(map(str, (service, repo, repo / "src"))),
           "USER_SERVICE_FRONTEND_URL": "https://app.example.test"}
    run = subprocess.run([sys.executable, "-c", _LOGGING_RUN, "clin-one@example.com"],
                         cwd=service, env=env, capture_output=True, text=True, timeout=120)
    assert (run.returncode, run.stdout) == (1, ""), run.stderr[-500:]
    *logs, last = run.stderr.splitlines()
    assert last == "provision_clinician: failed (RuntimeError)"
    assert "clin-one" not in run.stderr and "555-555" not in run.stderr
    for event in ("structlog_event", "stdlib_event"):
        (line,) = [text for text in logs if event in text]
        assert "*@example.com" in line and isinstance(json.loads(line), dict)


@pytest.mark.parametrize("environment,service_env,password", [
    ("production", None, "Synthetic-Pg-Passw0rd-9f3b7c1d"),
    ("staging", "production", "Synthetic-Pg-Passw0rd-9f3b7c1d"),
    (None, "production", "Synthetic-Pg-Passw0rd-9f3b7c1d"),
    ("production", "production", None),
], ids=["service-env-unset", "mismatch", "bare-env-unset", "no-password"])
def test_mvp_105_an_unsafe_strict_shell_is_refused_before_the_database_is_reached(
        monkeypatch, capsys, environment, service_env, password) -> None:
    reached = []

    async def get_pool(*args, **kwargs):
        reached.append(args)
        raise RuntimeError("the database was reached")

    monkeypatch.setattr(ConnectionPoolManager, "get_pool", get_pool)
    monkeypatch.setenv("USER_SERVICE_FRONTEND_URL", "https://app.example.test")
    for name, value in (("ENVIRONMENT", environment), ("USER_SERVICE_ENV", service_env),
                        ("POSTGRES_PASSWORD", password)):
        monkeypatch.delenv(name, raising=False)
        if value is not None:
            monkeypatch.setenv(name, value)
    rc = cli.main(list(REQUIRED))
    captured = capsys.readouterr()
    assert (rc, captured.out, reached) == (1, "", [])
    assert captured.err.splitlines()[-1].startswith("provision_clinician: ")
    assert password is None or password not in captured.err


# --- Beyond the brief's block: the service and the endpoint ---


@pytest.mark.parametrize("role,on_call,backup", [
    (UserRole.USER, False, False), (UserRole.SYSTEM, False, False), (UserRole.ADMIN, True, False),
    (UserRole.ADMIN, False, True),
])
def test_mvp_105_the_service_creates_only_clinicians_and_admins(env, role, on_call, backup) -> None:
    result = asyncio.run(env.svc.provision_privileged_account(
        email=EMAIL, display_name="Dr One", phone_e164=PHONE, role=role, on_call=on_call, backup=backup))
    assert (result.success, result.error_code) == (False, "INVALID_ROLE")
    assert asyncio.run(env.users.count()) == 0


def test_mvp_105_the_account_is_saved_as_itself_and_the_token_is_not_in_the_result_repr(env, monkeypatch) -> None:
    seen, save = [], env.users.save_with_preferences

    async def spy(user, preferences, **kwargs):
        seen.append((get_current_user_id(), str(user.user_id), preferences.user_id == user.user_id))
        return await save(user, preferences, **kwargs)

    monkeypatch.setattr(env.users, "save_with_preferences", spy)
    result = asyncio.run(env.svc.provision_privileged_account(
        email=" Clin-1@Test.Invalid ", display_name=" Dr One ", phone_e164=PHONE, role=UserRole.CLINICIAN))
    assert result.success and seen == [(str(result.user_id), str(result.user_id), True)]
    assert result.setup_token and result.setup_token not in repr(result)
    user = asyncio.run(env.users.get_by_id(result.user_id))
    assert (user.email, user.display_name) == (EMAIL, "Dr One")


def test_mvp_105_a_weak_password_does_not_use_up_the_link(env) -> None:
    _, lines = _run(env, *REQUIRED)
    client = _client(env)
    weak = _setup(client, _token(lines[1]), "alllowercase1")
    assert weak.status_code == 400 and weak.json()["detail"]["code"] == "WEAK_PASSWORD"
    assert "alllowercase1" not in weak.text
    assert _setup(client, _token(lines[1])).status_code == 204


def test_mvp_105_the_link_expires_after_72_hours(env) -> None:
    _, lines = _run(env, *REQUIRED)
    issued = env.clock.now
    client = _client(env)
    env.clock.now = issued + timedelta(hours=72)
    late = _setup(client, _token(lines[1]))
    assert late.status_code == 400 and late.json()["detail"]["code"] == "INVALID_TOKEN"
    env.clock.now = issued + timedelta(hours=72, seconds=-1)
    assert _setup(client, _token(lines[1])).status_code == 204


def test_mvp_105_another_purposes_token_sets_no_password(env) -> None:
    _, lines = _run(env, *REQUIRED)
    user = _user(env, lines[0])
    token = asyncio.run(env.tokens.issue(user.user_id, "email_verification", timedelta(hours=1)))
    assert _setup(_client(env), token).json()["detail"]["code"] == "INVALID_TOKEN"
    assert not _is_password(_user(env, lines[0]), "NewPassw0rd")


@pytest.mark.parametrize("change", [
    {"deleted_at": datetime.now(UTC)}, {"role": UserRole.USER}, {"status": AccountStatus.SUSPENDED},
], ids=["deleted", "patient", "suspended"])
def test_mvp_105_the_link_is_refused_once_the_account_is_not_an_active_privileged_one(env, change) -> None:
    _, lines = _run(env, *REQUIRED)
    user = env.users._users[_user(env, lines[0]).user_id]  # the stored row: a read returns a copy (WS-14.F2)
    before = user.password_hash
    for name, value in change.items():
        setattr(user, name, value)
    response = _setup(_client(env), _token(lines[1]))
    assert response.status_code == 400 and response.json()["detail"]["code"] == "INVALID_TOKEN"
    assert user.password_hash == before


def test_mvp_105_a_store_failure_is_not_reported_as_a_bad_link(env, monkeypatch) -> None:
    async def broken(*args, **kwargs):
        raise RuntimeError("store down")

    monkeypatch.setattr(env.tokens, "consume", broken)
    response = _setup(_client(env), "any-token")
    assert response.status_code == 500 and response.json()["detail"]["code"] == "CHANGE_FAILED"
    assert "store down" not in response.text


@pytest.mark.parametrize("step", ["get_by_id", "set_password_hash"])
def test_mvp_105_a_failed_password_write_is_a_500_and_sets_no_password(env, monkeypatch, step) -> None:
    _, lines = _run(env, *REQUIRED)

    async def broken(*args, **kwargs):
        raise RuntimeError("store down")

    with monkeypatch.context() as patch:
        patch.setattr(env.users, step, broken)
        response = _setup(_client(env), _token(lines[1]))
    assert response.status_code == 500 and response.json()["detail"]["code"] == "CHANGE_FAILED"
    assert "store down" not in response.text
