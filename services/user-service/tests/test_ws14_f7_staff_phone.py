"""WS-14.F7: an operator changes the phone number of a clinician or admin, who cannot change it in the app."""
from __future__ import annotations

import asyncio
import contextlib
import io
import re
from pathlib import Path
from types import SimpleNamespace
from uuid import UUID, uuid4

import pytest
from fixtures import InMemoryAccountTokenRepository, InMemoryUserPreferencesRepository, InMemoryUserRepository

from scripts import provision_clinician as cli
from solace_security import audit_runtime
from solace_security.audit import AuditEventType, AuditOutcome
from solace_security.audit_runtime import sanitize_details
from src.domain.entities import User
from src.domain.service import UserService
from src.domain.value_objects import AccountStatus, UserRole
from src.infrastructure.password_service import PasswordConfig, PasswordService

OLD, NEW = "+15555550100", "+15555550177"


@pytest.fixture(autouse=True)
def _own_event_loop_policy():
    """``asyncio.run`` (here and in the CLI) leaves the policy without a loop; other suites' tests still need theirs."""
    policy = asyncio.get_event_loop_policy()
    asyncio.set_event_loop_policy(asyncio.DefaultEventLoopPolicy())
    yield
    asyncio.set_event_loop_policy(policy)


class _Trail:
    """The audit writer: each row, and the stored number at that moment. The rows at ``fails`` are refused."""

    def __init__(self, users) -> None:
        self.users, self.rows, self.numbers, self.fails, self.cancels = users, [], [], (), None

    async def write(self, event_type, **fields) -> int:
        turn = len(self.rows)
        self.rows.append((event_type, fields))
        self.numbers.append((await self.users.get_by_id(fields["subject_user_id"])).phone_number)
        if turn in self.fails:
            raise OSError("connection to 10.0.0.1 as solace_app")
        if turn == self.cancels:
            asyncio.get_running_loop().call_soon(self.task.cancel)
            await asyncio.sleep(0.01)
        return turn


class _Users(InMemoryUserRepository):
    async def get_by_id(self, user_id):
        return await super().get_by_id(UUID(str(user_id)))


@pytest.fixture
def env(monkeypatch):
    users = _Users()
    svc = UserService(user_repository=users, preferences_repository=InMemoryUserPreferencesRepository(),
                      account_token_repository=InMemoryAccountTokenRepository(),
                      password_service=PasswordService(PasswordConfig()))
    trail, closed = _Trail(users), []
    monkeypatch.setattr(audit_runtime, "_runtime", SimpleNamespace(writer=trail))

    async def factory():
        trail.task = asyncio.current_task()

        async def close() -> None:
            closed.append(True)
        return svc, close

    def account(role: UserRole = UserRole.CLINICIAN, *, on_call: bool = False):
        user = User(email=f"{uuid4().hex[:8]}@test.invalid", password_hash="h", display_name="Dr One", role=role,
                    status=AccountStatus.ACTIVE, email_verified=True, phone_number=OLD, is_on_call=on_call)
        asyncio.run(users.save(user))
        return user.user_id

    def number(user_id):
        return asyncio.run(users.get_by_id(user_id)).phone_number

    def run(*argv: str):
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = cli.main(["set-phone", *argv], service_factory=factory)
        assert OLD not in out.getvalue() + err.getvalue() and NEW not in out.getvalue() + err.getvalue()
        facts = dict(line.split("=", 1) for line in out.getvalue().splitlines())
        return code, facts, err.getvalue().splitlines()[-1]

    return SimpleNamespace(users=users, svc=svc, trail=trail, closed=closed, account=account, number=number, run=run,
                           factory=factory)


def _args(user_id, *more: str) -> tuple[str, ...]:
    return ("--user-id", str(user_id), "--phone", NEW, "--operator", "op.one", *more)


@pytest.mark.parametrize("role", [UserRole.CLINICIAN, UserRole.ADMIN])
def test_ws14_f7_an_operator_changes_the_number_of_staff(env, role) -> None:
    user_id = env.account(role)
    code, facts, last = env.run(*_args(user_id, "--confirm"))
    assert (code, env.number(user_id), env.closed) == (0, NEW, [True])
    assert facts == {"user_id": str(user_id), "role": role.value, "status": "active", "on_call": "no", "result": "changed"}
    assert last.startswith("provision_clinician: ")
    assert env.trail.numbers == [OLD, NEW]  # the first row is there before the change
    for (event_type, row), outcome in zip(env.trail.rows, (AuditOutcome.PARTIAL, AuditOutcome.SUCCESS), strict=True):
        assert (event_type, row["outcome"], row["action"]) == (AuditEventType.ADMIN_ACTION, outcome, "set_staff_phone")
        assert (row["actor_id"], row["resource_id"], row["subject_user_id"]) == ("op.one", str(user_id), str(user_id))
        assert sanitize_details(row["details"]) == row["details"] == {"role": role.value} and "5555550" not in repr(row)


def test_ws14_f7_without_confirm_it_only_shows_whose_number_it_is(env) -> None:
    user_id = env.account()
    code, facts, last = env.run(*_args(user_id))
    assert (code, facts["result"], env.number(user_id), env.trail.rows) == (0, "dry_run", OLD, [])
    assert "nothing was changed" in last and "--confirm" in last


def test_ws14_f7_the_run_without_confirm_says_that_somebody_is_on_call(env) -> None:
    assert env.run(*_args(env.account(on_call=True)))[1]["on_call"] == "yes"


def test_ws14_f7_facts_that_cannot_be_written_do_not_hide_the_change(env, monkeypatch) -> None:
    """The operator trusts the last line after exit 1: it must not say that nothing was changed."""
    class Closed(io.StringIO):
        def write(self, _text):
            raise BrokenPipeError

    user_id, err = env.account(), io.StringIO()
    monkeypatch.setattr(cli.sys, "stdout", Closed())
    with contextlib.redirect_stderr(err):
        code = cli.main(["set-phone", *_args(user_id, "--confirm")], service_factory=env.factory)
    last = err.getvalue().splitlines()[-1]
    assert (code, env.number(user_id)) == (1, NEW)
    assert "nothing was changed" not in last and "result=changed" in last


def test_ws14_f7_a_patient_and_an_unknown_id_are_refused(env) -> None:
    """A patient's number is theirs (``PUT /users/me``); an operator must not put one into their crisis page."""
    patient = env.account(UserRole.USER)
    for user_id in (patient, uuid4()):
        code, facts, last = env.run(*_args(user_id, "--confirm"))
        assert (code, facts) == (2, {}) and "nothing was changed" in last
    assert env.number(patient) == OLD and env.trail.rows == []


def test_ws14_f7_the_service_itself_refuses_a_patient(env) -> None:
    patient = env.account(UserRole.USER)
    assert asyncio.run(env.svc.set_staff_phone(patient, NEW)).error_code == "INVALID_ROLE"
    assert asyncio.run(env.svc.set_staff_phone(uuid4(), NEW)).error_code == "USER_NOT_FOUND"
    assert env.number(patient) == OLD


def test_ws14_f7_without_the_first_audit_row_nothing_changes(env, monkeypatch) -> None:
    user_id, env.trail.fails = env.account(), (0,)
    code, facts, last = env.run(*_args(user_id, "--confirm"))
    assert (code, facts["result"], env.number(user_id)) == (1, "failed", OLD)
    assert "nothing was changed" in last and "10.0.0.1" not in last
    monkeypatch.setattr(audit_runtime, "_runtime", None)  # dev without a key: no trail at all
    code, facts, last = env.run(*_args(user_id, "--confirm"))
    assert (code, facts, env.number(user_id)) == (1, {}, OLD)
    assert "the audit trail is not configured; nothing was changed" in last


def test_ws14_f7_a_missing_last_row_is_reported(env) -> None:
    user_id, env.trail.fails = env.account(), (1,)
    code, facts, last = env.run(*_args(user_id, "--confirm"))
    assert (code, facts["result"], env.number(user_id)) == (1, "changed", NEW) and "audit row" in last


def test_ws14_f7_a_change_without_an_answer_says_so(env, monkeypatch) -> None:
    async def broken(*_, **__):
        raise OSError("connection to 10.0.0.1")

    user_id = env.account()
    monkeypatch.setattr(env.users, "update_profile", broken)
    code, facts, last = env.run(*_args(user_id, "--confirm"))
    assert (code, facts["result"]) == (1, "failed") and "may be changed" in last and "10.0.0.1" not in last
    assert [row["outcome"] for _, row in env.trail.rows] == [AuditOutcome.PARTIAL, AuditOutcome.ERROR]


def test_ws14_f7_a_ctrl_c_does_not_stop_it_half_way(env) -> None:
    user_id, env.trail.cancels = env.account(), 0
    code, facts, _ = env.run(*_args(user_id, "--confirm"))
    assert (code, facts["result"], env.number(user_id), len(env.trail.rows)) == (0, "changed", NEW, 2)


@pytest.mark.parametrize("bad", [("--phone", "5555550177"), ("--phone", ""), ("--operator", "op@example.com"),
                                 ("--user-id", "secret"), ("--email", "secret@example.com")])
def test_ws14_f7_bad_arguments_are_not_repeated(env, bad) -> None:
    code, facts, last = env.run(*_args(env.account()), *bad)
    assert (code, facts) == (2, {}) and "secret" not in last and "op@" not in last and "5555550177" not in last


def test_ws14_f7_the_runbook_runs_the_command_after_the_proof() -> None:
    text = (Path(__file__).resolve().parents[3] / "docs/runbooks/clinician-onboarding.md").read_text(encoding="utf-8")
    section = re.search(r"^### A clinician with a new phone number$(.*?)(?=^#)", text, re.M | re.S)[1]
    assert section.index("Prove who is asking") < section.index("scripts.provision_clinician set-phone")
    assert "No command" not in section
    # the run without --confirm shows an id and a duty, no name: the operator compares the person before
    assert section.index("on-call-clinicians") < section.index("scripts.provision_clinician set-phone") and "shows whose number" not in section
    restore = (Path(__file__).resolve().parents[3] / "docs/runbooks/backup-restore.md").read_text(encoding="utf-8")
    assert "clinician-onboarding.md#a-clinician-with-a-new-phone-number" in restore  # it brings the old number back
