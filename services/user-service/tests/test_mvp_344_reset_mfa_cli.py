"""MVP-344 (WS-08.F1): an operator's command takes a lost second factor off an account, and ends its sessions."""
from __future__ import annotations

import asyncio
import contextlib
import io
import signal
import time
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace
from uuid import uuid4

import pyotp
import pytest
from identity_testkit import (
    PASSWORD,
    bearer,
    build_identity_app,
    client_for,
    install_audit_spy,
    login,
    seed_totp,
    seed_user,
)

from scripts import reset_mfa as cli
from solace_infrastructure.database import ConnectionPoolManager
from solace_security import audit_runtime
from solace_security.audit import AuditEventType as E
from solace_security.audit import AuditOutcome as O
from src import mfa
from src.domain.value_objects import AccountStatus, UserRole

EMAIL = "doc@example.com"
CODE = "abcde-fghij"
LOGIN = "/api/v1/auth/login"
VERIFY = "/api/v1/auth/mfa/verify"
START = "/api/v1/auth/mfa/enroll/start"
CONFIRM = "/api/v1/auth/mfa/enroll/confirm"
ME = {"email": EMAIL, "password": PASSWORD}


@pytest.fixture(autouse=True)
def _own_event_loop_policy():
    """``asyncio.run`` (here and in the command) leaves the policy without a loop; other suites' tests still need theirs."""
    policy = asyncio.get_event_loop_policy()
    asyncio.set_event_loop_policy(asyncio.DefaultEventLoopPolicy())
    yield
    asyncio.set_event_loop_policy(policy)


@pytest.fixture
def waits() -> None:
    """For a test that signs in right after the reset: the command really waits."""


@pytest.fixture(autouse=True)
def _no_waiting(request, monkeypatch) -> None:
    """The command waits for the end of a second, half of one on average, unless the test asks for ``waits``."""
    async def go_on(second: int) -> None:
        return None

    if "waits" not in request.fixturenames:
        monkeypatch.setattr(cli, "_wait_until_after", go_on)


class World:
    """The identity stack in process, and the command on the same stores."""

    def __init__(self, *, role: UserRole = UserRole.CLINICIAN, enrolled: bool = True, **fields) -> None:
        self.app, self.state = build_identity_app()
        self.rows: list[tuple] = []
        self.done: list[str] = []
        self.audit_fails_at: int | None = None
        self.user = asyncio.run(seed_user(self.state, email=EMAIL, role=role, **fields))
        self.uid = str(self.user.user_id)
        if enrolled:
            asyncio.run(seed_totp(self.state, self.user, recovery_codes=[CODE]))
        self.sessions = [asyncio.run(self.state.session_manager.create_session(user=self.user)) for _ in range(2)]
        for store, name in ((self.state.session_manager, "revoke_all_user_sessions"),
                            (self.state.password_reset_store, "revoke"), (self.state.mfa_repository, "delete_for_user")):
            self._note(store, name)

    def _note(self, store, name: str) -> None:
        original = getattr(store, name)

        async def noted(*args, **kwargs):
            result = await original(*args, **kwargs)
            self.done.append(name)
            return result

        setattr(store, name, noted)

    async def _write_audit(self, event_type, **fields) -> None:
        if len(self.rows) == self.audit_fails_at:
            raise ConnectionError(f"synthetic-secret {EMAIL}")
        self.rows.append((event_type, fields))
        self.done.append(f"audit {fields['outcome'].value}")

    async def factory(self):
        async def close() -> None:
            self.done.append("closed")

        return cli.ResetTools(
            users=self.state.user_repository, factors=self.state.mfa_repository,
            external_accounts=self.state.oauth_account_repository,
            reset_links=self.state.password_reset_store, account_links=self.state.account_token_repository,
            blacklist=self.state.token_blacklist, sessions=self.state.session_manager,
            revoker=self.state.session_revoker, write_audit=self._write_audit), close

    def run(self, *argv: str) -> tuple[int, list[str], list[str]]:
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = cli.main(list(argv), service_factory=self.factory)
        text = out.getvalue() + err.getvalue()
        assert not [private for private in (EMAIL, "Test User", "synthetic-secret", CODE, "Traceback") if private in text], text
        return code, out.getvalue().splitlines(), err.getvalue().splitlines()

    def reset(self, reason: str = "lost_device", *more: str) -> tuple[int, dict[str, str], list[str]]:
        code, out, err = self.run("--user-id", self.uid, "--reason", reason, "--operator", "ops.jane", *more)
        return code, dict(line.split("=", 1) for line in out), err

    def has_factor(self) -> bool:
        return asyncio.run(self.state.mfa_repository.get_factor(self.user.user_id)) is not None

    def open_sessions(self) -> int:
        return len(asyncio.run(self.state.session_manager.get_user_sessions(self.user.user_id)))

    def link(self) -> str:
        token_hash = uuid4().hex * 2
        asyncio.run(self.state.password_reset_store.issue(
            self.user.user_id, token_hash, datetime.now(UTC) + timedelta(minutes=30)))
        return token_hash

    def link_works(self, token_hash: str) -> bool:
        return asyncio.run(self.state.password_reset_store.redeem(token_hash)) is not None

    def setup_link(self) -> str:
        """The operator's set-password link of a new account."""
        return asyncio.run(self.state.account_token_repository.issue(self.user.user_id, "account_setup", timedelta(hours=72)))

    def setup_link_works(self, token: str) -> bool:
        return asyncio.run(self.state.user_service.complete_account_setup(token, "a" * 60)).success

    def asks(self, conversation):
        """What ``conversation`` returns, which gets a client of the routes."""
        async def talk():
            async with client_for(self.app) as c:
                return await conversation(c)

        return asyncio.run(talk())

    def untouched(self) -> bool:
        return (self.has_factor(), self.open_sessions()) == (True, 2)


# --- What it does ---


def test_mvp_344_without_confirm_the_command_only_says_what_it_would_do() -> None:
    world = World()
    link = world.link()
    code, out, err = world.reset()
    assert code == 0 and world.rows == [] and world.done == ["closed"]
    assert out == {"user_id": world.uid, "role": "clinician", "status": "active", "on_call": "no", "second_factor": "yes",
                   "open_sessions": "2", "result": "dry_run"}
    for part in ("--confirm", "second factor", "session", "reset link", "audit row"):
        assert part in err[-1]
    assert world.untouched() and world.link_works(link)


@pytest.mark.parametrize("reason", ["lost_device", "lost_codes", "compromised"])
def test_mvp_344_a_reset_ends_the_factor_the_sessions_and_the_links(reason) -> None:
    world = World()
    link = world.link()
    code, out, err = world.reset(reason, "--confirm")
    assert (code, out["result"], out["open_sessions"]) == (0, "reset", "2")
    assert not world.has_factor() and world.open_sessions() == 0 and not world.link_works(link)
    assert not asyncio.run(world.state.mfa_repository.consume_recovery_code(world.user.user_id, CODE))
    for session in world.sessions:  # their access tokens stop too, in every service
        assert asyncio.run(world.state.token_blacklist.is_session_revoked(str(session.session_id)))
    assert "password" in err[-1] and "enroll" in err[-1]


def test_mvp_344_the_audit_trail_names_the_operator_the_reason_and_the_account() -> None:
    world = World()
    assert world.reset("lost_codes", "--confirm")[0] == 0
    who = {"actor_id": "ops.jane", "actor_type": "system", "action": "reset_mfa", "resource_type": "user_account",
           "resource_id": world.uid, "subject_user_id": world.uid}
    assert world.rows == [
        (E.ADMIN_ACTION, {**who, "outcome": O.PARTIAL, "details": {"reason_code": "lost_codes", "role": "clinician"}}),
        (E.ADMIN_ACTION, {**who, "outcome": O.SUCCESS,
                          "details": {"reason_code": "lost_codes", "role": "clinician", "count": 2}})]


def test_mvp_344_the_row_comes_first_and_the_sessions_end_before_and_after_the_deletion() -> None:
    """Whoever signs in with the lost phone while the command runs passed the old factor: that session ends as well."""
    world = World()
    delete = world.state.mfa_repository.delete_for_user

    async def a_sign_in_just_before(user_id):
        await world.state.session_manager.create_session(user=world.user)
        return await delete(user_id)

    world.state.mfa_repository.delete_for_user = a_sign_in_just_before
    code, out, _err = world.reset("compromised", "--confirm")
    assert (code, out["result"]) == (0, "reset") and world.open_sessions() == 0
    assert world.done == ["audit partial", "revoke_all_user_sessions", "revoke", "delete_for_user",
                          "revoke_all_user_sessions", "audit success", "closed"]
    assert world.rows[-1][1]["details"]["count"] == 3


@pytest.mark.parametrize("spelling", [EMAIL, "  Doc@Example.com "])
def test_mvp_344_the_account_can_be_named_by_its_address(spelling) -> None:
    world = World()
    code, out, _err = world.run("--email", spelling, "--reason", "lost_device", "--operator", "ops.jane", "--confirm")
    assert code == 0 and f"user_id={world.uid}" in out and not world.has_factor()


@pytest.mark.parametrize("role, answer", [
    (UserRole.CLINICIAN, "mfa_enrollment_required"), (UserRole.ADMIN, "mfa_enrollment_required"),
    (UserRole.USER, "access_token")])
def test_mvp_344_after_a_reset_staff_enroll_again_and_a_patient_signs_in(role, answer) -> None:
    world = World(role=role)

    async def sign_in() -> dict:
        async with client_for(world.app) as c:
            return await login(c, email=EMAIL)

    assert "mfa_token" in asyncio.run(sign_in())
    assert world.reset("lost_device", "--confirm")[0] == 0
    assert answer in asyncio.run(sign_in())


@pytest.mark.parametrize("reason", ["lost_device", "compromised"])
def test_mvp_344_the_set_password_link_of_a_new_account_ends_too(reason) -> None:
    """It sets a password as a reset link does, for 72 hours."""
    world = World(enrolled=reason == "lost_device")
    token = world.setup_link()
    assert world.reset(reason, "--confirm")[0] == 0
    assert not world.setup_link_works(token)


# --- A password that somebody else knows (WS-03.F7) ---


async def _forgotten(c, world: World, new: str) -> int:
    """The person uses the link that "Forgot password" mails, and nothing else."""
    await world.state.password_reset.request_reset(EMAIL)
    answer = await c.post("/api/v1/auth/password/reset",
                          json={"token": world.state.reset_mailer.sent[-1][1], "new_password": new})
    return answer.status_code


@pytest.mark.parametrize("enrolled", [True, False])
def test_ws03_f7_compromised_makes_the_old_password_unusable_and_only_a_mailed_link_opens_the_account(enrolled) -> None:
    """Before this, whoever knew the password put a factor of their own on the account while the mail was on its way."""
    world = World(enrolled=enrolled)
    held = world.asks(lambda c: login(c, email=EMAIL))
    code, _out, err = world.reset("compromised", "--confirm")
    assert code == 0 and "Forgot password" in err[-1] and "password alone opens" not in err[-1]
    assert world.asks(lambda c: c.post(LOGIN, json=ME)).status_code == 401
    assert not world.has_factor()
    if not enrolled:
        assert _error(world.asks(lambda c: c.post(START, headers=bearer(held["enrollment_token"])))) == (401, "MFA_TOKEN_INVALID")
    assert world.asks(lambda c: _forgotten(c, world, "Another-Horse-10")) == 200
    assert world.asks(lambda c: c.post(LOGIN, json=ME)).status_code == 401
    assert "enrollment_token" in world.asks(lambda c: login(c, email=EMAIL, password="Another-Horse-10"))


@pytest.mark.parametrize("reason", ["lost_device", "lost_codes"])
def test_ws03_f7_the_other_reasons_leave_the_password_alone(reason) -> None:
    world = World()
    assert world.reset(reason, "--confirm")[0] == 0
    assert world.asks(lambda c: c.post(LOGIN, json=ME)).status_code == 200


def test_ws03_f7_the_dry_run_of_compromised_says_the_order_and_that_the_password_goes() -> None:
    world = World()
    said = world.reset("compromised")[2][-1]
    assert "Forgot password" in said and "unusable" in said and "before" in said
    assert world.asks(lambda c: c.post(LOGIN, json=ME)).status_code == 200
    assert "unusable" not in world.reset("lost_device")[2][-1]


def test_ws03_f7_a_way_to_end_the_sessions_that_closes_the_password_says_so() -> None:
    assert "password" in World(enrolled=False).reset("lost_device")[2][-1]


# --- A sign-in that began before the reset ---


def _error(response) -> tuple[int, str]:
    return response.status_code, response.json()["error"]["code"]


async def _enroll(c, token: str):
    """The answers of start and confirm; the second is None when the first refused."""
    start = await c.post(START, headers=bearer(token))
    if start.status_code != 200:
        return start, None
    code = pyotp.TOTP(start.json()["secret"]).now()
    return start, await c.post(CONFIRM, headers=bearer(token), json={"code": code})


@pytest.mark.parametrize("reason", ["lost_device", "compromised"])
def test_mvp_344_an_enrollment_token_of_before_the_reset_enrolls_nothing(reason) -> None:
    """Two logins gave two tokens. One enrolled, or none; whoever holds either has no need of the password any more."""
    world = World(enrolled=False)
    used, unused = (world.asks(lambda c: login(c, email=EMAIL))["enrollment_token"] for _ in range(2))
    if reason == "lost_device":
        assert world.asks(lambda c: _enroll(c, used))[1].status_code == 200
    assert world.reset(reason, "--confirm")[0] == 0
    for token in (used, unused):
        for path in (START, CONFIRM):
            r = world.asks(lambda c, path=path, token=token: c.post(path, headers=bearer(token), json={"code": "123456"}))
            assert _error(r) == (401, "MFA_TOKEN_INVALID")
    assert not world.has_factor()


def test_mvp_344_a_challenge_of_before_the_reset_opens_nothing_after_the_new_enrollment(waits) -> None:
    world = World()
    challenge = world.asks(lambda c: login(c, email=EMAIL))["mfa_token"]
    time.sleep(1 - time.time() % 1)  # all of it fits into one second, and a token does not tell when in it it was issued
    assert world.reset("lost_device", "--confirm")[0] == 0
    fresh = world.asks(lambda c: login(c, email=EMAIL))["enrollment_token"]
    _start, done = world.asks(lambda c: _enroll(c, fresh))  # at once: the reset refuses no sign-in of after it
    assert done.status_code == 200 and "access_token" in done.json()
    r = world.asks(lambda c: c.post(VERIFY, json={"mfa_token": challenge, "recovery_code": done.json()["recovery_codes"][0]}))
    assert _error(r) == (401, "MFA_TOKEN_INVALID")


def test_mvp_344_a_reset_reaches_back_as_far_as_the_longest_token_lives(monkeypatch) -> None:
    world = World(enrolled=False)
    token = world.asks(lambda c: login(c, email=EMAIL))["enrollment_token"]
    monkeypatch.setattr(mfa, "time", SimpleNamespace(time=lambda: time.time() + 595))  # nearly its whole life has passed
    asyncio.run(mfa.end_sign_ins_under_way(world.state.token_blacklist, world.user.user_id))
    assert _error(world.asks(lambda c: c.post(START, headers=bearer(token)))) == (401, "MFA_TOKEN_INVALID")


def test_mvp_344_a_second_reset_ends_the_sign_ins_since_the_first_one_and_nobody_elses() -> None:
    world = World(enrolled=False)
    asyncio.run(seed_user(world.state, email="other@example.com", role=UserRole.ADMIN))
    assert world.reset("compromised", "--confirm")[0] == 0
    asyncio.run(world.state.user_repository.reset_password(  # by the mailed link: the reset made the old one unusable
        world.user.user_id, world.state.password_service.hash_password(PASSWORD)))
    between, other = (world.asks(lambda c, who=who: login(c, email=who))["enrollment_token"]
                      for who in (EMAIL, "other@example.com"))
    assert world.reset("compromised", "--confirm")[0] == 0
    assert _error(world.asks(lambda c: c.post(START, headers=bearer(between)))) == (401, "MFA_TOKEN_INVALID")
    assert world.asks(lambda c: c.post(START, headers=bearer(other))).status_code == 200


def _reset_while_the_session_begins(world: World, monkeypatch) -> list[cli.Report]:
    """The command runs whole between the right code and the session."""
    create, reports = world.state.session_manager.create_session, []

    async def slow(*args, **kwargs):
        monkeypatch.setattr(world.state.session_manager, "create_session", create)
        tools, _close = await world.factory()
        args_ = cli.build_parser().parse_args(
            ["--user-id", world.uid, "--reason", "lost_device", "--operator", "ops.jane", "--confirm"])  # keeps the password
        reports.append(await cli.reset(args_, tools))
        return await create(*args, **kwargs)

    monkeypatch.setattr(world.state.session_manager, "create_session", slow)
    return reports


def _rows(spy) -> list[tuple]:
    return [(call["event_type"], call["outcome"], call["details"].get("reason_code")) for call in spy.calls]


@pytest.mark.parametrize("step", ["verify", "enroll"])
def test_mvp_344_a_sign_in_whose_factor_goes_before_its_session_exists_gets_none(monkeypatch, step) -> None:
    world = World(enrolled=step == "verify")
    first = world.asks(lambda c: login(c, email=EMAIL))
    reports, spy = _reset_while_the_session_begins(world, monkeypatch), install_audit_spy(monkeypatch)
    if step == "verify":
        r = world.asks(lambda c: c.post(VERIFY, json={"mfa_token": first["mfa_token"], "recovery_code": CODE}))
    else:
        _start, r = world.asks(lambda c: _enroll(c, first["enrollment_token"]))
    assert [report.exit_code for report in reports] == [0]
    assert _error(r) == (401, "MFA_TOKEN_INVALID") and "recovery_codes" not in r.text  # codes of a factor that is gone
    assert world.open_sessions() == 0 and not world.has_factor()
    # A refusal, and not an outage of the session store as well: whoever reads the trail would look for one.
    before = [] if step == "verify" else [
        (E.AUTH_MFA_ENROLLED, O.SUCCESS, None), (E.AUTH_TOKEN_REVOKED, O.SUCCESS, "mfa_enrolled")]
    assert _rows(spy) == [*before, (E.AUTH_LOGIN_SUCCEEDED, O.SUCCESS, "recovery_code" if step == "verify" else None),
                          (E.AUTH_MFA_FAILED, O.DENIED, "mfa_token_refused")]


@pytest.mark.parametrize("step", ["verify", "enroll"])
def test_mvp_344_a_factor_that_cannot_be_looked_up_again_starts_no_session(monkeypatch, step) -> None:
    world = World(enrolled=step == "verify")
    asyncio.run(world.state.session_manager.revoke_all_user_sessions(world.user.user_id))
    first = world.asks(lambda c: login(c, email=EMAIL))
    create = world.state.session_manager.create_session

    async def down(*args, **kwargs):
        raise ConnectionError("synthetic-secret")

    async def then_the_store_fails(*args, **kwargs):
        monkeypatch.setattr(world.state.mfa_repository, "get_factor", down)
        return await create(*args, **kwargs)

    monkeypatch.setattr(world.state.session_manager, "create_session", then_the_store_fails)
    spy = install_audit_spy(monkeypatch)
    if step == "verify":
        r = world.asks(lambda c: c.post(VERIFY, json={"mfa_token": first["mfa_token"], "recovery_code": CODE}))
        assert _error(r) == (503, "IDENTITY_BACKEND_UNAVAILABLE")
    else:  # the factor can be on, and nobody can show its codes again
        _start, r = world.asks(lambda c: _enroll(c, first["enrollment_token"]))
        assert r.status_code == 200 and set(r.json()) == {"recovery_codes"}
    assert world.open_sessions() == 0
    assert _rows(spy)[-1] == (E.AUTH_LOGIN_FAILED, O.ERROR, "session_unavailable")  # this one is an outage


def test_mvp_344_a_password_change_during_the_enrollment_costs_the_session_but_not_the_codes(monkeypatch) -> None:
    """Its refusal is a 401 like that of a factor that is gone, but this factor is on and nobody can show its codes again."""
    world = World(enrolled=False)
    first = world.asks(lambda c: login(c, email=EMAIL))
    create = world.state.session_manager.create_session

    async def after_a_change(*args, **kwargs):
        await world.state.user_repository.overwrite(world.user.model_copy(update={"password_hash": "changed"}))
        return await create(*args, **kwargs)

    monkeypatch.setattr(world.state.session_manager, "create_session", after_a_change)
    spy = install_audit_spy(monkeypatch)
    _start, r = world.asks(lambda c: _enroll(c, first["enrollment_token"]))
    assert r.status_code == 200 and set(r.json()) == {"recovery_codes"}
    assert world.has_factor() and world.open_sessions() == 0
    assert _rows(spy)[-1] == (E.AUTH_LOGIN_FAILED, O.DENIED, "account_unavailable")


# --- An account without a factor ---


@pytest.mark.parametrize("reason", ["lost_device", "lost_codes"])
@pytest.mark.parametrize("confirm", [(), ("--confirm",)])
def test_mvp_344_without_a_factor_there_is_nothing_to_reset(reason, confirm) -> None:
    world = World(enrolled=False)
    code, out, err = world.reset(reason, *confirm)
    assert (code, out["second_factor"], out["result"]) == (0, "no", "nothing_to_do")
    assert "no second factor" in err[-1] and "--reason compromised" in err[-1]
    assert world.open_sessions() == 2 and world.rows == []


def test_mvp_344_a_compromised_account_without_a_factor_loses_its_sessions_all_the_same() -> None:
    world = World(enrolled=False)
    link = world.link()
    asyncio.run(seed_totp(world.state, world.user, confirmed=False))  # somebody else can have begun this one
    assert world.reset("compromised")[1]["result"] == "dry_run" and world.open_sessions() == 2
    code, out, _err = world.reset("compromised", "--confirm")
    assert (code, out["second_factor"], out["result"]) == (0, "no", "sessions_ended")
    assert world.open_sessions() == 0 and not world.link_works(link) and not world.has_factor()
    assert [fields["outcome"] for _type, fields in world.rows] == [O.PARTIAL, O.SUCCESS]


def test_mvp_344_a_second_run_finds_nothing_left() -> None:
    world = World()
    assert world.reset("lost_device", "--confirm")[1]["result"] == "reset"
    code, out, _err = world.reset("lost_device", "--confirm")
    assert (code, out["result"]) == (0, "nothing_to_do")


def test_mvp_344_a_suspended_account_and_one_on_call_are_shown_as_such() -> None:
    world = World(status=AccountStatus.SUSPENDED, is_on_call=True)
    code, out, _err = world.reset()
    assert (code, out["status"], out["on_call"]) == (0, "suspended", "yes")


# --- It fails closed ---


def test_mvp_344_without_the_audit_row_nothing_is_done() -> None:
    world = World()
    world.audit_fails_at = 0
    code, out, err = world.reset("compromised", "--confirm")
    assert (code, out["result"]) == (1, "failed") and "nothing was changed" in err[-1] and "ConnectionError" in err[-1]
    assert world.untouched() and world.done == ["closed"]


@pytest.mark.parametrize("store, name, step", [
    ("session_manager", "revoke_all_user_sessions", "sessions"), ("password_reset_store", "revoke", "reset links"),
    ("account_token_repository", "revoke", "set a password"), ("token_blacklist", "add_step_up", "sign-ins"),
    ("mfa_repository", "delete_for_user", "second factor")])
def test_mvp_344_a_step_that_fails_keeps_the_factor_and_the_run_can_be_repeated(monkeypatch, store, name, step) -> None:
    world = World()

    async def down(*args, **kwargs):
        raise ConnectionError(f"synthetic-secret {EMAIL}")

    add = world.state.token_blacklist.add

    async def down_for_sign_ins(key, expires_at):  # the same store ends the sessions
        return await (down() if key.startswith("mfa_step_up:") else add(key, expires_at))

    with monkeypatch.context() as outage:
        if name == "add_step_up":
            outage.setattr(world.state.token_blacklist, "add", down_for_sign_ins)
        else:
            outage.setattr(getattr(world.state, store), name, down)
        code, out, err = world.reset("lost_device", "--confirm")
    assert (code, out["result"]) == (1, "failed") and step in err[-1] and "again" in err[-1]
    assert world.has_factor() and world.rows[-1][1]["outcome"] is O.ERROR
    assert world.reset("lost_device", "--confirm")[1]["result"] == "reset" and not world.has_factor()


def test_mvp_344_a_deletion_whose_answer_was_lost_is_not_called_undone(monkeypatch) -> None:
    world = World()
    delete = world.state.mfa_repository.delete_for_user

    async def commit_only(*args, **kwargs):
        await delete(*args, **kwargs)
        raise ConnectionError

    with monkeypatch.context() as outage:
        outage.setattr(world.state.mfa_repository, "delete_for_user", commit_only)
        code, _out, err = world.reset("lost_device", "--confirm")
    assert code == 1 and "may be deleted" in err[-1] and "--reason compromised" in err[-1]
    assert world.open_sessions() == 0


def test_mvp_344_sessions_that_may_be_left_after_the_deletion_are_told_with_the_way_to_end_them(monkeypatch) -> None:
    world = World()
    revoke, calls = world.state.session_manager.revoke_all_user_sessions, []

    async def fails_the_second_time(*args, **kwargs):
        calls.append(args)
        if len(calls) == 2:
            await world.state.session_manager.create_session(user=world.user)
            raise ConnectionError
        return await revoke(*args, **kwargs)

    with monkeypatch.context() as outage:
        outage.setattr(world.state.session_manager, "revoke_all_user_sessions", fails_the_second_time)
        code, out, err = world.reset("lost_device", "--confirm")
    assert (code, out["result"]) == (1, "failed") and not world.has_factor() and world.open_sessions() == 1
    assert "is deleted" in err[-1] and "--reason compromised" in err[-1]
    assert world.rows[-1][1]["outcome"] is O.ERROR
    assert world.reset("compromised", "--confirm")[1]["result"] == "sessions_ended" and world.open_sessions() == 0


_LEFT_TO_DO = {"lost_device": "The password alone opens the account now", "compromised": "The password is unusable"}  # WS-03.F7


@pytest.mark.parametrize("reason, enrolled, result, done", [
    ("lost_device", True, "reset", "is deleted"), ("compromised", True, "reset", "is deleted"),
    ("compromised", False, "sessions_ended", "no second factor")])
def test_mvp_344_a_missing_last_row_is_told_and_leaves_only_the_enrollment_to_do(reason, enrolled, result, done) -> None:
    world = World(enrolled=enrolled)
    world.audit_fails_at = 1
    code, out, err = world.reset(reason, "--confirm")
    assert (code, out["result"]) == (1, result) and "audit" in err[-1] and done in err[-1]
    assert _LEFT_TO_DO[reason] in err[-1] and "enroll a new second factor at once" in err[-1]
    assert "nothing else" not in err[-1]
    assert not world.has_factor() and world.open_sessions() == 0


# --- Interrupted ---


def _ctrl_c(world: World, monkeypatch, store, name: str, *, times: int = 1) -> tuple[int, dict[str, str], list[str]]:
    original = getattr(store, name)

    async def interrupted(*args, **kwargs):
        monkeypatch.setattr(store, name, original)
        for _ in range(times):
            asyncio.get_running_loop().call_soon(signal.raise_signal, signal.SIGINT)
            await asyncio.sleep(0.05)
        return await original(*args, **kwargs)

    monkeypatch.setattr(store, name, interrupted)
    previous = signal.signal(signal.SIGINT, signal.default_int_handler)  # a background shell ignores SIGINT
    try:
        return world.reset("lost_device", "--confirm")
    finally:
        signal.signal(signal.SIGINT, previous)


def test_mvp_344_ctrl_c_before_the_first_step_changes_nothing(monkeypatch) -> None:
    world = World()
    code, _out, err = _ctrl_c(world, monkeypatch, world.state.mfa_repository, "get_factor")
    assert code == 1 and err[-1] == "reset_mfa: interrupted; nothing was changed" and world.untouched() and world.rows == []


@pytest.mark.parametrize("step", ["revoke_all_user_sessions", "delete_for_user"])
def test_mvp_344_ctrl_c_during_the_reset_lets_it_finish(monkeypatch, step) -> None:
    world = World()
    store = world.state.mfa_repository if step == "delete_for_user" else world.state.session_manager
    code, out, _err = _ctrl_c(world, monkeypatch, store, step)
    assert (code, out["result"]) == (0, "reset") and not world.has_factor() and world.open_sessions() == 0
    assert world.done[-2:] == ["audit success", "closed"]


def test_mvp_344_a_second_ctrl_c_says_that_the_reset_may_be_half_done(monkeypatch) -> None:
    world = World()
    code, _out, err = _ctrl_c(world, monkeypatch, world.state.mfa_repository, "delete_for_user", times=2)
    assert code == 1 and "half done" in err[-1] and "--reason compromised" in err[-1]


# --- Arguments ---

BY_ID = ("--user-id", "0d3f3f3e-0000-4000-8000-000000000001")
WHY = ("--reason", "lost_device")
WHO = ("--operator", "ops.jane")


@pytest.mark.parametrize("argv", [
    (*WHY, *WHO), (*BY_ID, "--email", EMAIL, *WHY, *WHO), (*BY_ID, *WHO), (*BY_ID, *WHY), ("--user-id", EMAIL, *WHY, *WHO),
    ("--email", "synthetic-secret", *WHY, *WHO), (*BY_ID, "--reason", "synthetic-secret", *WHO),
    (*BY_ID, *WHY, "--operator", EMAIL), (*BY_ID, *WHY, "--operator", ""), (*BY_ID, *WHY, "--operator", "Jane Doe"),
    (*BY_ID, *WHY, "--operator", "a" * 65), (*BY_ID, *WHY, *WHO, "leftover", EMAIL), (*BY_ID, *WHY, *WHO, "--conf"),
], ids=["no-account", "two-accounts", "no-reason", "no-operator", "id", "email", "reason", "operator-email", "operator-blank",
        "operator-name", "operator-long", "leftover", "abbreviated"])
def test_mvp_344_bad_arguments_are_one_line_that_repeats_nothing(argv) -> None:
    world = World()
    code, out, err = world.run(*argv)
    assert (code, out, len(err)) == (2, [], 1) and "leftover" not in err[0] and "Jane" not in err[0]
    assert world.untouched() and world.done == []


@pytest.mark.parametrize("who", [("--user-id", str(uuid4())), ("--email", "nobody@example.com")])
def test_mvp_344_an_unknown_or_deleted_account_is_told_and_nothing_is_done(who) -> None:
    world = World()
    code, out, err = world.run(*who, *WHY, *WHO, "--confirm")
    assert (code, out) == (3, []) and "no such account" in err[-1] and world.untouched() and world.rows == []
    asyncio.run(world.state.user_repository.delete(world.user.user_id))
    assert world.reset("compromised", "--confirm")[0] == 3


# --- The operator's shell ---


@pytest.fixture
def shell(monkeypatch, tmp_path):
    """The environment of the container, without the database: the pool is a stand-in."""
    monkeypatch.chdir(tmp_path)
    reached: list[str] = []

    async def get_pool(*args, **kwargs):
        reached.append("pool")
        return SimpleNamespace()

    async def close_all() -> None:
        reached.append("closed")

    monkeypatch.setattr(ConnectionPoolManager, "get_pool", get_pool)
    monkeypatch.setattr(ConnectionPoolManager, "close_all_pools", close_all)
    monkeypatch.setenv("AUDIT_HMAC_KEY", "k" * 40)
    monkeypatch.setenv("AUDIT_HMAC_RETIRED_KEYS_JSON", "[]")
    monkeypatch.setenv("REDIS_URL", "redis://:synthetic-secret@127.0.0.1:1/0")
    monkeypatch.delenv("AUTH_BLACKLIST_BACKEND", raising=False)
    audit_runtime.reset_audit_runtime()
    yield SimpleNamespace(env=monkeypatch, reached=reached)
    audit_runtime.reset_audit_runtime()


def _redis_answers(shell) -> list[int]:
    pings: list[int] = []

    class Client:
        async def ping(self):
            pings.append(1)
            return True

        async def aclose(self):
            shell.reached.append("redis closed")

    shell.env.setattr(cli.redis_asyncio, "from_url", lambda url, **kwargs: Client())
    return pings


def _in_shell(capsys, *more: str) -> tuple[int, str, str]:
    code = cli.main([*BY_ID, *WHY, *WHO, *more])
    captured = capsys.readouterr()
    assert "synthetic-secret" not in captured.out + captured.err
    return code, captured.out, captured.err.splitlines()[-1]


@pytest.mark.parametrize("missing, named", [
    ("REDIS_URL", "REDIS_URL"), ("AUDIT_HMAC_KEY", "AUDIT_HMAC_KEY"), ("the redis server", "redis"),
    ("a shared revocation store", "AUTH_BLACKLIST_BACKEND")])
@pytest.mark.parametrize("confirm", [(), ("--confirm",)])
def test_mvp_344_no_environment_runs_it_without_the_session_store_and_the_audit_trail(
        shell, capsys, missing, named, confirm) -> None:
    if missing in ("REDIS_URL", "AUDIT_HMAC_KEY"):
        shell.env.delenv(missing)
    if missing != "the redis server":
        _redis_answers(shell)
    if missing == "a shared revocation store":
        shell.env.setenv("AUTH_BLACKLIST_BACKEND", "memory")
    code, out, last = _in_shell(capsys, *confirm)
    assert (code, out) == (1, "") and last.startswith("reset_mfa: ") and named in last
    assert missing == "REDIS_URL" or shell.reached[-1] == "closed"


def test_mvp_344_an_audit_write_that_hangs_ends_in_time(shell) -> None:
    """The reset waits for it, and is shielded from the first Ctrl-C."""
    _redis_answers(shell)
    shell.env.setattr(cli, "_AUDIT_TIMEOUT_SECONDS", 0.05)

    async def hangs(*args, **kwargs):
        await asyncio.Event().wait()

    async def write():
        tools, close = await cli.default_service_factory()
        shell.env.setattr(audit_runtime._runtime.writer, "write", hangs)
        try:
            await asyncio.wait_for(tools.write_audit(E.ADMIN_ACTION), 5)
        finally:
            await close()

    began = time.monotonic()
    with pytest.raises(TimeoutError):
        asyncio.run(write())
    assert time.monotonic() - began < 4


@pytest.mark.parametrize("environment, service_env", [
    ("production", None), ("staging", "production"), (None, "production"), ("production", "production")])
def test_mvp_344_an_unsafe_strict_shell_is_refused_before_the_database_is_reached(
        shell, capsys, environment, service_env) -> None:
    for name, value in (("ENVIRONMENT", environment), ("USER_SERVICE_ENV", service_env)):
        shell.env.delenv(name, raising=False)
        if value is not None:
            shell.env.setenv(name, value)
    shell.env.delenv("POSTGRES_PASSWORD", raising=False)
    code, out, _last = _in_shell(capsys, "--confirm")
    assert (code, out, shell.reached) == (1, "", [])


def test_mvp_344_the_guard_knows_every_secret_that_the_command_reads() -> None:
    assert {"POSTGRES_PASSWORD", "REDIS_URL", "AUDIT_HMAC_KEY", "ENCRYPTION_MASTER_KEY", "ENCRYPTION_SEARCH_HASH_SALT"} == set(
        cli.REQUIRED_SECRETS)


def test_mvp_344_the_revocation_outlives_the_longest_access_token_of_the_service(shell, monkeypatch) -> None:
    """The lifetime comes from the setting that the service itself reads."""
    monkeypatch.setenv("USER_SERVICE_ACCESS_TOKEN_EXPIRE_MINUTES", "45")
    pings = _redis_answers(shell)

    async def build():
        tools, close = await cli.default_service_factory()
        await close()
        return tools

    tools = asyncio.run(build())
    assert tools.sessions._revoked_for == timedelta(minutes=46) and pings == [1]
    assert tools.sessions._token_life == 46 * 60
    assert shell.reached == ["pool", "redis closed", "closed"]


def test_mvp_344_the_facts_alone_are_on_stdout(capsys) -> None:
    world = World()
    capsys.readouterr()

    async def noisy():
        print("a library banner")
        return await world.factory()

    code = cli.main(["--user-id", world.uid, *WHY, *WHO, "--confirm"], service_factory=noisy)
    out, _err = capsys.readouterr()
    assert code == 0 and [line.split("=")[0] for line in out.splitlines()] == [
        "user_id", "role", "status", "on_call", "second_factor", "open_sessions", "result"]
