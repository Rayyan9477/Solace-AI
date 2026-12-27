"""WS-14.F2: a user change writes only the columns it means to change (in-memory store).

``tests/realinfra/accounts-roster-consent-erasure/test_ws14_f2_column_updates_pg.py`` holds the same checks on Postgres.
"""
from __future__ import annotations

import ast
import asyncio
import inspect
import re
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from uuid import uuid4

import pytest
import structlog
from fastapi import HTTPException
from fixtures import (
    InMemoryAccountTokenRepository,
    InMemoryUserPreferencesRepository,
    InMemoryUserRepository,
)

from src.api_auth import LoginRequest, login
from src.domain.entities import User
from src.domain.service import UserService
from src.domain.value_objects import AccountStatus, UserRole
from src.infrastructure import postgres_repository, repository
from src.infrastructure.mfa_repository import InMemoryMFARepository
from src.infrastructure.oauth_account_repository import InMemoryOAuthAccountRepository
from src.mfa import MFAService
from src.oauth import _mark_email_verified

OLD, NEW, REHASHED = "synthetic-old", "synthetic-new", "synthetic-rehashed"
EMAIL, PASSWORD = "pat-1@test.invalid", "Password123"
SRC = Path(__file__).resolve().parents[1] / "src"


class _Passwords:
    """The right password verifies against ``OLD`` only, and ``OLD`` always needs a new hash."""

    async def hash_password_async(self, password: str) -> str:
        return self.hash_password(password)

    async def verify_password_async(self, password: str, hashed: str) -> SimpleNamespace:
        return self.verify_password(password, hashed)

    def hash_password(self, password: str) -> str:
        return "synthetic-hash"

    def verify_password(self, password: str, hashed: str) -> SimpleNamespace:
        return SimpleNamespace(is_valid=password == PASSWORD and hashed == OLD, needs_rehash=True, new_hash=REHASHED,
                               algorithm_used=SimpleNamespace(value="bcrypt"))


class _Sessions:
    def __init__(self) -> None:
        self.created: list[object] = []

    async def create_session(self, *, user, ip_address, user_agent, displaced) -> SimpleNamespace:
        self.created.append(user.user_id)
        return SimpleNamespace(session_id=uuid4())

    def ends_at(self, session) -> None:
        return None


class _Events:
    def __init__(self) -> None:
        self.verified: list[object] = []

    async def publish_email_verified(self, user_id) -> None:
        self.verified.append(user_id)


@pytest.fixture
async def env() -> SimpleNamespace:
    users, tokens, prefs = InMemoryUserRepository(), InMemoryAccountTokenRepository(), InMemoryUserPreferencesRepository()
    passwords, sessions, events = _Passwords(), _Sessions(), _Events()
    svc = UserService(user_repository=users, preferences_repository=prefs, password_service=passwords,
                      account_token_repository=tokens, event_publisher=events,
                      oauth_account_repository=InMemoryOAuthAccountRepository())
    user = await users.save(User(
        email=EMAIL, password_hash=OLD, display_name="Pat One", status=AccountStatus.ACTIVE, email_verified=True,
        phone_number="+15555550100", bio="synthetic bio", login_attempts=2,
        locked_until=datetime.now(UTC) - timedelta(hours=1)))
    return SimpleNamespace(users=users, tokens=tokens, prefs=prefs, svc=svc, passwords=passwords, sessions=sessions,
                           events=events, uid=user.user_id)


def _set(env: SimpleNamespace, **columns) -> None:
    """Change the stored row, as another request does."""
    for name, value in columns.items():
        setattr(env.users._users[env.uid], name, value)


def _row(env: SimpleNamespace) -> dict:
    return env.users._users[env.uid].model_dump() | {"is_backup": env.uid in env.users._backup}


def _erase(env: SimpleNamespace) -> None:
    row = env.users._users[env.uid]
    del env.users._users_by_email[row.email]
    row.soft_delete()
    env.users._users_by_email[row.email] = env.uid


def _change_the_rest(env: SimpleNamespace) -> None:
    """An on-call change, and every other column that no caller under test may write."""
    env.users._backup.add(env.uid)
    _set(env, is_on_call=True, phone_number="+15555550123", role=UserRole.CLINICIAN, timezone="Asia/Tokyo",
         locale="ja-JP", bio="changed bio", avatar_url="https://cdn.test.invalid/a.png")


CHANGES = {
    "on-call": _change_the_rest,
    "suspended": lambda env: _set(env, status=AccountStatus.SUSPENDED),
    "erased": _erase,
}


async def _profile(env) -> str:
    result = await env.svc.update_user(env.uid, display_name="Pat Two")
    return result.error_code or f"ok:{result.user.display_name}"


async def _good_attempt(env) -> str:
    return "ok" if await env.svc.record_login_attempt(env.uid, success=True) else "refused"


async def _bad_attempt(env) -> str:
    await env.svc.record_login_attempt(env.uid, success=False)
    return "done"


async def _password(env) -> str:
    result = await env.svc.change_password(env.uid, PASSWORD, NEW)
    return result.error_code or "ok"


async def _pending(env) -> None:
    _set(env, status=AccountStatus.PENDING_VERIFICATION, email_verified=False, email_verification_token="legacy")
    env.link = await env.tokens.issue(env.uid, "email_verification", timedelta(hours=24))


async def _verify(env) -> str:
    result = await env.svc.verify_email(env.uid, env.link)
    return result.error_code or "ok"


async def _verify_by_link_only(env) -> str:
    result = await env.svc.verify_email(None, env.link)
    return result.error_code or "ok"


async def _google(env) -> str:
    state = SimpleNamespace(user_repository=env.users)
    try:
        user = await _mark_email_verified(state, await env.users.get_by_email(EMAIL))
    except HTTPException as error:
        return str(error.status_code)
    return "ok" if user.can_login()[0] else "blocked"


async def _login(env) -> str:
    request = SimpleNamespace(client=None, headers={}, app=SimpleNamespace(
        state=SimpleNamespace(service=SimpleNamespace(
            increment_stat=lambda name: None, mfa_service=MFAService(InMemoryMFARepository())))))
    pair = SimpleNamespace(access_token="a", refresh_token="r", token_type="bearer", expires_in=60)
    try:
        await login(LoginRequest(email=EMAIL, password=PASSWORD), request, password_service=env.passwords,
                    jwt_service=SimpleNamespace(generate_token_pair=lambda **claims: pair),
                    user_repository=env.users, user_service=env.svc, session_manager=env.sessions)
    except HTTPException as error:
        assert env.sessions.created == []
        return f"{error.status_code}:{error.detail['code']}"
    return "ok"


ATTEMPT = {"login_attempts", "locked_until", "last_login", "updated_at"}
VERIFIED = {"email_verified", "email_verification_token", "status", "updated_at"}
NO_LOGIN = "401:INVALID_CREDENTIALS"
# caller: (what it writes, its answers, what it still writes when the account is suspended in between)
CALLERS = {
    _profile: ({"display_name", "updated_at"}, ("ok:Pat Two", "ok:Pat Two", "USER_NOT_FOUND"),
               {"display_name", "updated_at"}),
    _good_attempt: (ATTEMPT, ("ok", "refused", "refused"), set()),
    _bad_attempt: ({"login_attempts", "locked_until", "updated_at"}, ("done", "done", "done"),
                   {"login_attempts", "locked_until", "updated_at"}),
    _password: ({"password_hash", "updated_at"}, ("ok", "CHANGE_FAILED", "USER_NOT_FOUND"), set()),
    _verify: (VERIFIED, ("ok", "ok", "INVALID_TOKEN"), VERIFIED - {"status"}),
    _verify_by_link_only: (VERIFIED, ("ok", "ok", "INVALID_TOKEN"), VERIFIED - {"status"}),
    _google: (VERIFIED, ("ok", "blocked", "403"), VERIFIED - {"status"}),
    _login: (ATTEMPT | {"password_hash"}, ("ok", NO_LOGIN, NO_LOGIN), set()),
}


async def _during(env, change, *work):
    """Run ``work`` with ``change`` made after its reads and before its write: the test holds the row's lock."""
    async with env.users._lock:
        tasks = [asyncio.create_task(w) for w in work]
        for _ in range(50):
            await asyncio.sleep(0)
        assert not all(task.done() for task in tasks)
        change()
        between = _row(env)
    return between, await asyncio.gather(*tasks)


@pytest.mark.parametrize("change", CHANGES)
@pytest.mark.parametrize("caller", CALLERS, ids=lambda c: c.__name__.strip("_"))
async def test_ws14_f2_a_change_made_in_between_is_kept(env, caller, change) -> None:
    writes, answers, writes_if_suspended = CALLERS[caller]
    if writes is VERIFIED:
        await _pending(env)
    between, (answer,) = await _during(env, lambda: CHANGES[change](env), caller(env))
    after = _row(env)
    expected = {"on-call": writes, "suspended": writes_if_suspended, "erased": set()}[change]
    assert {name for name in after if after[name] != between[name]} == expected
    assert answer == dict(zip(CHANGES, answers, strict=True))[change]
    assert env.events.verified == ([env.uid] if caller in (_verify, _verify_by_link_only) and answer == "ok" else [])


async def test_ws14_f2_overlapping_failed_logins_are_all_counted_and_lock_the_account(env) -> None:
    _set(env, login_attempts=0, locked_until=None)
    await _during(env, lambda: None, *(_bad_attempt(env) for _ in range(5)))
    row = _row(env)
    assert row["login_attempts"] == 5
    assert timedelta(minutes=29) < row["locked_until"] - datetime.now(UTC) <= timedelta(minutes=30)


@pytest.mark.parametrize("caller", [_good_attempt, _login], ids=["attempt", "login"])
async def test_ws14_f2_a_good_login_does_not_lift_a_lock_set_in_between(env, caller) -> None:
    until = datetime.now(UTC) + timedelta(minutes=30)
    _, (answer,) = await _during(env, lambda: _set(env, login_attempts=5, locked_until=until), caller(env))
    row = _row(env)
    assert (row["login_attempts"], row["locked_until"], row["last_login"]) == (5, until, None)
    assert answer in ("refused", NO_LOGIN)


@pytest.mark.parametrize("change", [
    lambda env: None,
    lambda env: _set(env, login_attempts=5, locked_until=datetime.now(UTC) + timedelta(minutes=30)),
    CHANGES["suspended"],
    CHANGES["erased"],
], ids=["unchanged", "locked", "suspended", "erased"])
@pytest.mark.parametrize("caller", [_good_attempt, _login], ids=["attempt", "login"])
async def test_ws14_f2_a_good_login_that_cannot_be_recorded_is_refused(env, monkeypatch, caller, change) -> None:
    async def broken(user_id) -> bool:
        async with env.users._lock:
            raise RuntimeError("store down")

    monkeypatch.setattr(env.users, "record_login_success", broken)
    with structlog.testing.capture_logs() as logs:
        between, (answer,) = await _during(env, lambda: change(env), caller(env))
    assert answer == ("refused" if caller is _good_attempt else NO_LOGIN) and env.sessions.created == []
    after = _row(env)
    assert {name for name in after if after[name] != between[name]} <= {"password_hash", "updated_at"}
    assert [e["error_type"] for e in logs if e["event"] == "login_attempt_record_failed"] == ["RuntimeError"]


async def test_ws14_f2_of_two_overlapping_password_changes_one_wins(env) -> None:
    changes = [env.svc.change_password(env.uid, PASSWORD, f"{NEW}-{i}") for i in range(2)]
    _, results = await _during(env, lambda: None, *changes)
    (winner,) = (i for i, result in enumerate(results) if result.success)
    assert _row(env)["password_hash"] == f"{NEW}-{winner}"
    assert (results[1 - winner].error_code, results[1 - winner].error) == ("CHANGE_FAILED", "Password change failed")


async def test_ws14_f2_a_login_does_not_put_back_a_password_changed_in_between(env) -> None:
    _, (answer,) = await _during(env, lambda: _set(env, password_hash=NEW), _login(env))
    assert answer == NO_LOGIN
    assert _row(env)["password_hash"] == NEW


async def test_ws14_f2_a_suspended_account_cannot_change_its_password(env) -> None:
    _set(env, status=AccountStatus.SUSPENDED)
    assert await _password(env) == "CHANGE_FAILED" and _row(env)["password_hash"] == OLD


async def test_ws14_f2_a_failed_write_does_not_use_up_the_verification_link(env, monkeypatch) -> None:
    async def broken(*args, **kwargs):
        raise RuntimeError(f"store down: {args} {kwargs}")

    await _pending(env)
    before = _row(env)
    with monkeypatch.context() as patch, structlog.testing.capture_logs() as logs:
        for step in ("update", "mark_email_verified"):
            patch.setattr(env.users, step, broken, raising=False)
        assert await _verify(env) == "VERIFICATION_FAILED"
    assert _row(env) == before and env.events.verified == [] and env.link not in repr(logs)
    assert await _verify(env) == "ok" and env.events.verified == [env.uid]


async def test_ws14_f2_of_parallel_uses_of_one_link_one_verifies(env) -> None:
    await _pending(env)
    _, answers = await _during(env, lambda: None, *(_verify_by_link_only(env) for _ in range(5)))
    assert answers.count("ok") == 1 and set(answers) <= {"ok", "INVALID_TOKEN", "ALREADY_VERIFIED"}
    assert env.events.verified == [env.uid]


async def test_ws14_f2_the_erasure_scrubs_everything_and_keeps_what_it_does_not_own(env) -> None:
    _set(env, email_verification_token="legacy")
    _, (anonymized,) = await _during(env, lambda: _change_the_rest(env), env.users.anonymize(env.uid))
    row = _row(env)
    assert anonymized is True
    scrubbed = {
        "email": f"deleted_{env.uid}@deleted.solace-ai.com", "display_name": "Deleted User", "password_hash": "DELETED",
        "phone_number": None, "avatar_url": None, "bio": None, "email_verified": False,
        "email_verification_token": None, "is_on_call": False, "is_backup": False, "status": AccountStatus.INACTIVE,
    }
    assert {name: row[name] for name in scrubbed} == scrubbed and row["deleted_at"] is not None
    assert (row["timezone"], row["locale"], row["role"]) == ("Asia/Tokyo", "ja-JP", UserRole.CLINICIAN)

    assert await env.users.anonymize(env.uid) is True
    assert _row(env) == row
    assert await env.users.get_by_email(EMAIL) is None


async def test_ws14_f2_the_erasure_also_scrubs_a_row_that_was_only_marked_deleted(env) -> None:
    deleted_at = datetime.now(UTC) - timedelta(days=1)
    _set(env, deleted_at=deleted_at)
    await env.users.anonymize(env.uid)
    row = _row(env)
    assert (row["deleted_at"], row["bio"], row["phone_number"], row["password_hash"]) == (
        deleted_at, None, None, "DELETED")


# --- No production code can write a whole users row from an entity it read earlier ---


def test_ws14_f2_only_the_two_inserts_take_a_user_entity() -> None:
    for owner in (repository.UserRepository, repository.AccountTokenRepository,
                  postgres_repository.PostgresUserRepository, postgres_repository.PostgresAccountTokenRepository):
        takes_a_user = {
            name for name, method in inspect.getmembers(owner, inspect.isfunction)
            for parameter in inspect.signature(method).parameters.values()
            if str(parameter.annotation).split(" |")[0] == "User"
        }
        assert takes_a_user <= {"save", "save_with_preferences"}, owner
        if issubclass(owner, repository.UserRepository):
            assert not hasattr(owner, "update")


def _updates_users(source: str) -> bool:
    """Whether ``source`` holds an UPDATE of the users table, or of a table that is filled in later."""
    return re.search(r'\bUPDATE\s+(ONLY\s+)?([{%]|("?\w+"?\.)?"?users\b)', source, re.IGNORECASE) is not None


@pytest.mark.parametrize("statement", [
    "UPDATE {self._table} SET x", "UPDATE {schema}.users SET x", "UPDATE users SET x", "UPDATE public.users SET x",
    "update Public.Users set x", "UPDATE\n    public.users\nSET x", 'UPDATE "public"."users" SET x',
    "UPDATE ONLY users SET x", "UPDATE %s SET x",
])
def test_ws14_f2_the_guard_sees_every_spelling_of_the_statement(statement) -> None:
    assert _updates_users(statement)


def test_ws14_f2_the_guard_leaves_other_tables_alone() -> None:
    assert not _updates_users("UPDATE public.account_tokens SET x; UPDATE users_archive SET x; DO UPDATE SET x")


def test_ws14_f2_no_production_code_calls_a_whole_row_update_of_a_user() -> None:
    calls, statements = [], []
    for path in SRC.rglob("*.py"):
        source = path.read_text(encoding="utf-8")
        for node in ast.walk(ast.parse(source)):
            if (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "update"
                    and "user_repo" in ast.unparse(node.func.value)):
                calls.append(f"{path.name}:{node.lineno}")
        if path.name != "postgres_repository.py" and _updates_users(source):
            statements.append(path.name)
    assert calls == [] and statements == []
