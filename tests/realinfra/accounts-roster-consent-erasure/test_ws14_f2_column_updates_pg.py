"""WS-14.F2: on Postgres, as solace_app, a user change writes only the columns it means to change.

``services/user-service/tests/test_ws14_f2_column_updates.py`` holds the same checks on the in-memory store.
"""
from __future__ import annotations

import asyncio
import contextlib
import traceback
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace
from uuid import uuid4

import asyncpg
import pytest
import pytest_asyncio
import structlog
from fastapi import BackgroundTasks, HTTPException
from starlette.exceptions import HTTPException as StarletteHTTPException

from solace_security.phi_codec import get_phi_codec

pytestmark = [pytest.mark.realinfra, pytest.mark.integration]
OLD, NEW, REHASHED = "synthetic-old", "synthetic-new", "synthetic-rehashed"
PASSWORD, PHONE = "Password123", "+15555550100"


class _Passwords:
    """The right password verifies against ``OLD`` only, and ``OLD`` needs a new hash unless a test says otherwise."""

    needs_rehash = True

    async def hash_password_async(self, password: str) -> str:
        return self.hash_password(password)

    async def verify_password_async(self, password: str, hashed: str) -> SimpleNamespace:
        return self.verify_password(password, hashed)

    def hash_password(self, password: str) -> str:
        return "synthetic-hash"

    def verify_password(self, password: str, hashed: str) -> SimpleNamespace:
        return SimpleNamespace(is_valid=password == PASSWORD and hashed == OLD, needs_rehash=self.needs_rehash,
                               new_hash=REHASHED, algorithm_used=SimpleNamespace(value="bcrypt"))


class _Recorder:
    """The sessions that were created and the verifications that were announced."""

    def __init__(self) -> None:
        self.sessions: list[object] = []
        self.verified: list[object] = []

    async def create_session(self, *, user, ip_address, user_agent, displaced) -> SimpleNamespace:
        self.sessions.append(user.user_id)
        return SimpleNamespace(session_id=uuid4())

    def ends_at(self, session) -> None:
        return None

    async def publish_email_verified(self, user_id) -> None:
        self.verified.append(user_id)


@pytest_asyncio.fixture(loop_scope="session")
async def env(us, cpm_default, superuser_conn, seed_user) -> SimpleNamespace:
    role = await cpm_default.fetchrow("SELECT rolname, rolsuper, rolbypassrls FROM pg_roles WHERE rolname = current_user")
    assert tuple(role) == ("solace_app", False, False)
    pg = us.mod("infrastructure.postgres_repository")
    users, tokens, prefs = (pg.PostgresUserRepository(), pg.PostgresAccountTokenRepository(),
                            pg.PostgresUserPreferencesRepository())
    passwords, seen = _Passwords(), _Recorder()
    svc = us.mod("domain.service").UserService(
        user_repository=users, preferences_repository=prefs, password_service=passwords,
        account_token_repository=tokens, event_publisher=seen,
        oauth_account_repository=us.mod("infrastructure.oauth_account_repository").PostgresOAuthAccountRepository())
    email = f"pat-{uuid4().hex[:12]}@test.invalid"
    uid = await seed_user(
        email=email, role="user", status="active", locale="en-US", email_verified=True, password_hash=OLD,
        phone_number=PHONE, bio="synthetic bio", login_attempts=2, locked_until=datetime.now(UTC) - timedelta(hours=1))

    async def change(columns: str) -> None:
        await superuser_conn.execute(f"UPDATE users SET {columns} WHERE id = $1", uid)  # noqa: S608

    async def row() -> dict:
        return dict(await superuser_conn.fetchrow("SELECT * FROM users WHERE id = $1", uid))

    return SimpleNamespace(us=us, users=users, tokens=tokens, prefs=prefs, svc=svc, passwords=passwords, seen=seen,
                           uid=uid, email=email, change=change, row=row, conn=superuser_conn, pool=cpm_default)


CHANGES = {
    # An on-call change, and every other column that no caller under test may write.
    "on-call": """is_on_call = true, is_backup = true, phone_number = '+15555550123', role = 'clinician',
                  timezone = 'Asia/Tokyo', locale = 'ja-JP', bio = 'changed bio', avatar_url = 'https://cdn.test.invalid/a'""",
    "suspended": "status = 'suspended'",
    "erased": """deleted_at = now(), status = 'inactive', email = 'deleted_' || id || '@deleted.solace-ai.com',
                 display_name = 'Deleted User', password_hash = 'DELETED', phone_number = NULL, avatar_url = NULL,
                 bio = NULL, email_verified = false, email_verification_token = NULL, is_on_call = false""",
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
    await env.change("status = 'pending_verification', email_verified = false, email_verification_token = 'legacy'")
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
        user = await env.us.mod("oauth")._mark_email_verified(state, await env.users.get_by_email(env.email))
    except HTTPException as error:
        return str(error.status_code)
    return "ok" if user.can_login()[0] else "blocked"


async def _login(env) -> str:
    async def raised(_request, error):
        raise error

    api_auth = env.us.mod("api_auth")
    request = SimpleNamespace(client=None, headers={}, app=SimpleNamespace(
        exception_handlers={StarletteHTTPException: raised},
        state=SimpleNamespace(service=SimpleNamespace(
            increment_stat=lambda name: None,
            mfa_service=env.us.mod("mfa").MFAService(env.us.mod("infrastructure.mfa_repository").InMemoryMFARepository())))))
    pair = SimpleNamespace(access_token="a", refresh_token="r", token_type="bearer", expires_in=60)
    try:
        await api_auth.login(
            api_auth.LoginRequest(email=env.email, password=PASSWORD), request, password_service=env.passwords,
            jwt_service=SimpleNamespace(generate_token_pair=lambda **claims: pair),
            user_repository=env.users, user_service=env.svc, session_manager=env.seen,
            background_tasks=BackgroundTasks())
    except HTTPException as error:
        assert env.seen.sessions == []
        return f"{error.status_code}:{error.detail['code']}"
    return "ok"


async def _erasure(env) -> str:
    return str(int(await env.users.anonymize(env.uid)))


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


async def _until_waiting(conn: asyncpg.Connection, tasks: list[asyncio.Task]) -> None:
    """Return once one session per task waits for a lock."""
    try:
        async with asyncio.timeout(30):
            while await conn.fetchval("SELECT count(DISTINCT pid) FROM pg_locks WHERE NOT granted") < len(tasks):
                await asyncio.sleep(0.02)
    except BaseException:
        for task in tasks:
            task.cancel()
        raise


async def _during(env, columns: str, *work):
    """Run ``work`` while a change of ``columns`` is written but not committed; commit once ``work`` waits for it."""
    async with env.conn.transaction():
        await env.change(columns)
        between = await env.row()
        tasks = [asyncio.create_task(w) for w in work]
        await _until_waiting(env.conn, tasks)
    return between, await asyncio.gather(*tasks)


@pytest.mark.parametrize("change", CHANGES)
@pytest.mark.parametrize("caller", CALLERS, ids=lambda c: c.__name__.strip("_"))
async def test_ws14_f2_a_change_made_in_between_is_kept(env, caller, change) -> None:
    writes, answers, writes_if_suspended = CALLERS[caller]
    if writes is VERIFIED:
        await _pending(env)
    between, (answer,) = await _during(env, CHANGES[change], caller(env))
    after = await env.row()
    expected = {"on-call": writes, "suspended": writes_if_suspended, "erased": set()}[change]
    assert {name for name in after if after[name] != between[name]} == expected
    assert answer == dict(zip(CHANGES, answers, strict=True))[change]
    assert env.seen.verified == ([env.uid] if caller in (_verify, _verify_by_link_only) and answer == "ok" else [])


async def test_ws14_f2_overlapping_failed_logins_are_all_counted_and_lock_the_account(env) -> None:
    await _during(env, "login_attempts = 0, locked_until = NULL", *(_bad_attempt(env) for _ in range(5)))
    row = await env.row()
    assert row["login_attempts"] == 5
    assert timedelta(minutes=28) < row["locked_until"] - datetime.now(UTC) < timedelta(minutes=31)


@pytest.mark.parametrize("caller", [_good_attempt, _login], ids=["attempt", "login"])
async def test_ws14_f2_a_good_login_does_not_lift_a_lock_set_in_between(env, caller) -> None:
    between, (answer,) = await _during(
        env, "login_attempts = 5, locked_until = now() + interval '30 minutes'", caller(env))
    row = await env.row()
    assert (row["login_attempts"], row["locked_until"], row["last_login"]) == (5, between["locked_until"], None)
    assert answer in ("refused", NO_LOGIN)


@pytest.mark.parametrize("columns", [
    "timezone = 'UTC'", "login_attempts = 5, locked_until = now() + interval '30 minutes'", CHANGES["suspended"],
    CHANGES["erased"],
], ids=["usable", "locked", "suspended", "erased"])
async def test_ws14_f2_a_good_login_that_cannot_be_recorded_is_refused(env, monkeypatch, columns) -> None:
    """Parallel logins can use up the pool, so a client can cause this failure."""
    read, held = env.users.get_by_email, []
    manager = env.us.mod("infrastructure.postgres_repository").ConnectionPoolManager

    async def read_then_change_and_use_up_the_pool(email: str):
        user = await read(email)
        await env.change(columns)
        while len(held) < env.pool.get_max_size():
            held.append(await env.pool.acquire(timeout=10))
        return user

    monkeypatch.setattr(env.users, "get_by_email", read_then_change_and_use_up_the_pool)
    monkeypatch.setattr(env.users, "_acquire", lambda: manager.acquire("default", timeout=0.3 if held else 10))
    env.passwords.needs_rehash = False  # so that the first write is the record of the login
    try:
        with structlog.testing.capture_logs() as logs:
            answer = await _login(env)
    finally:
        for conn in held:
            await env.pool.release(conn)
    assert answer == NO_LOGIN and env.seen.sessions == [] and (await env.row())["last_login"] is None
    assert [e["error_type"] for e in logs if e["event"] == "login_attempt_record_failed"] == ["DatabaseError"]


@pytest.mark.parametrize("columns", [
    "timezone = 'UTC'", "login_attempts = 5, locked_until = now() + interval '30 minutes'", CHANGES["suspended"],
    CHANGES["erased"],
], ids=["usable", "locked", "suspended", "erased"])
async def test_mvp_213_the_strict_gate_refuses_and_writes_nothing_whatever_changed_meanwhile(
        env, monkeypatch, columns) -> None:
    """No proof of a second read of the account: the gate gives its one answer whatever the state is now (MVP-217)."""
    await _pending(env)
    read, between = env.users.get_by_email, []

    async def read_then_change(email: str):
        user = await read(email)
        await env.change(columns)
        between.append(await env.row())
        return user

    monkeypatch.setattr(env.users, "get_by_email", read_then_change)
    monkeypatch.setenv("USER_SERVICE_ENV", "staging")
    assert await _login(env) == NO_LOGIN
    assert [await env.row()] == between and env.seen.sessions == []


async def test_ws14_f2_of_two_overlapping_password_changes_one_wins(env) -> None:
    changes = [env.svc.change_password(env.uid, PASSWORD, f"{NEW}-{i}") for i in range(2)]
    _, results = await _during(env, "timezone = 'UTC'", *changes)
    (winner,) = (i for i, result in enumerate(results) if result.success)
    assert (await env.row())["password_hash"] == f"{NEW}-{winner}"
    assert (results[1 - winner].error_code, results[1 - winner].error) == ("CHANGE_FAILED", "Password change failed")


async def test_ws14_f2_a_login_does_not_put_back_a_password_changed_in_between(env) -> None:
    _, (answer,) = await _during(env, f"password_hash = '{NEW}'", _login(env))
    assert answer == NO_LOGIN
    assert (await env.row())["password_hash"] == NEW


async def test_ws14_f2_of_parallel_uses_of_one_link_one_verifies(env) -> None:
    await _pending(env)
    _, answers = await _during(env, "timezone = 'UTC'", *(_verify_by_link_only(env) for _ in range(5)))
    assert answers.count("ok") == 1 and set(answers) <= {"ok", "INVALID_TOKEN", "ALREADY_VERIFIED"}
    assert env.seen.verified == [env.uid]


async def test_ws14_f2_a_link_revoked_in_between_does_not_verify(env) -> None:
    await _pending(env)
    async with env.conn.transaction():
        await env.change("timezone = 'UTC'")
        task = asyncio.create_task(_verify(env))
        await _until_waiting(env.conn, [task])
        await env.conn.execute("UPDATE account_tokens SET used_at = now() WHERE user_id = $1", env.uid)
    assert await task == "INVALID_TOKEN" and (await env.row())["email_verified"] is False


def _decrypted(row: dict) -> dict:
    """The row with its PII readable: every encryption has a new nonce, so equal values differ at rest (MVP-218)."""
    codec = get_phi_codec()
    return row | {name: codec.decrypt(row[name], field=f"users.{name}", owner_id=row["id"])
                  for name in ("email", "display_name", "phone_number", "bio")}


async def test_ws14_f2_the_erasure_scrubs_everything_and_keeps_what_it_does_not_own(env) -> None:
    await env.change("email_verification_token = 'legacy'")
    entity = env.us.mod("domain.entities").User(
        user_id=env.uid, email=env.email, password_hash=OLD, display_name="Pat One", phone_number=PHONE, bio="b")
    entity.soft_delete()  # what the domain says a deleted user looks like
    _, (count,) = await _during(env, CHANGES["on-call"], _erasure(env))
    row = _decrypted(await env.row())
    assert count == "1"
    for name in ("email", "display_name", "password_hash", "phone_number", "avatar_url", "bio", "email_verified",
                 "email_verification_token", "is_on_call"):
        assert row[name] == getattr(entity, name), name
    assert (row["status"], row["is_backup"], row["deleted_at"] is None) == ("inactive", False, False)
    assert (row["timezone"], row["locale"], row["role"]) == ("Asia/Tokyo", "ja-JP", "clinician")

    await _erasure(env)
    assert _decrypted(await env.row()) == row
    assert await env.users.get_by_email(env.email) is None


async def test_ws14_f2_the_erasure_also_scrubs_a_row_that_was_only_marked_deleted(env) -> None:
    await env.change("deleted_at = now() - interval '1 day'")
    before = await env.row()
    await _erasure(env)
    row = await env.row()
    assert (row["deleted_at"], row["bio"], row["phone_number"], row["password_hash"]) == (
        before["deleted_at"], None, None, "DELETED")


@contextlib.asynccontextmanager
async def _refused_changes(env):
    """The database refuses every change of the user's row; its error quotes the whole row."""
    await env.change("locale = 'xx-XX'")
    await env.conn.execute("ALTER TABLE users ADD CONSTRAINT ws14_f2_refused CHECK (locale <> 'xx-XX') NOT VALID")
    try:
        yield
    finally:
        await env.conn.execute("ALTER TABLE users DROP CONSTRAINT ws14_f2_refused")


@pytest.mark.parametrize("caller", [*CALLERS, _erasure], ids=lambda c: c.__name__.strip("_"))
async def test_ws14_f2_a_refused_write_changes_nothing_and_quotes_nothing(env, caller) -> None:
    if caller in (_verify, _verify_by_link_only, _google):
        await _pending(env)
    async with _refused_changes(env):
        before = await env.row()
        with structlog.testing.capture_logs() as logs:
            try:
                shown = await caller(env)
            except Exception as error:
                shown = "".join(traceback.format_exception(error)) + repr(error)
        assert await env.row() == before and env.seen.verified == []
    for private in (OLD, NEW, REHASHED, env.email, PHONE, "synthetic bio"):
        assert private not in shown and private not in repr(logs)
    assert "CheckViolationError" in repr(logs)  # the write itself failed, and an operator can see why
    if caller is _good_attempt:
        assert shown == "refused"
    if caller in (_verify, _verify_by_link_only):
        assert await caller(env) == "ok" and env.seen.verified == [env.uid]


async def test_ws14_f2_the_token_stores_exception_quotes_neither_the_token_nor_the_row(env) -> None:
    await _pending(env)
    async with _refused_changes(env):
        with pytest.raises(env.us.mod("infrastructure.repository").RepositoryError) as raised:
            await env.tokens.complete_email_verification(env.link, user_repository=env.users)
    shown = "".join(traceback.format_exception(raised.value)) + repr(raised.value)
    for private in (env.link, OLD, env.email, PHONE, "synthetic bio"):
        assert private not in shown


async def test_d29_a_profile_update_stores_the_canonical_locale(env) -> None:
    result = await env.svc.update_user(env.uid, locale="fr_fr")

    assert result.success is True
    assert (result.user.locale, (await env.row())["locale"]) == ("fr-FR", "fr-FR")


async def test_mvp_329_an_empty_avatar_url_clears_the_column(env) -> None:
    assert (await env.svc.update_user(env.uid, avatar_url="https://cdn.example.test/me.png")).success is True
    result = await env.svc.update_user(env.uid, avatar_url="")

    assert result.success is True
    assert (result.user.avatar_url, (await env.row())["avatar_url"]) == ("", "")
