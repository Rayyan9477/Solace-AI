"""WS-14.F1: on Postgres, as solace_app, the account-setup link and the password succeed or fail together.

``services/user-service/tests/test_ws14_f1_account_setup_atomic.py`` holds the same checks on the in-memory store.
"""
from __future__ import annotations

import asyncio
import traceback
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace

import asyncpg
import pytest
import pytest_asyncio
import structlog

pytestmark = [pytest.mark.realinfra, pytest.mark.integration]
OLD, NEW, REFUSED = "argon2-synthetic-old", "argon2-synthetic-new", "argon2-refused-by-the-database"


@pytest_asyncio.fixture(loop_scope="session")
async def env(us, cpm_default, superuser_conn, seed_user) -> SimpleNamespace:
    pg = us.mod("infrastructure.postgres_repository")
    users, tokens = pg.PostgresUserRepository(), pg.PostgresAccountTokenRepository()
    svc = us.mod("domain.service").UserService(
        user_repository=users, preferences_repository=pg.PostgresUserPreferencesRepository(),
        account_token_repository=tokens)
    uid = await seed_user(role="clinician", status="active", locale="en-US", email_verified=True, password_hash=OLD)
    link = await tokens.issue(uid, "account_setup", timedelta(hours=72))

    async def stored(*columns: str) -> tuple:
        row = await superuser_conn.fetchrow("SELECT * FROM users WHERE id = $1", uid)
        return tuple(row[name] for name in columns)

    async def used() -> bool:
        return await superuser_conn.fetchval(
            "SELECT used_at IS NOT NULL FROM account_tokens WHERE user_id = $1 AND purpose = 'account_setup'", uid)

    return SimpleNamespace(users=users, tokens=tokens, svc=svc, uid=uid, link=link, stored=stored, used=used)


@pytest_asyncio.fixture(loop_scope="session")
async def refused_hash(superuser_conn):
    """The database refuses one password hash; the error's detail quotes the whole row, with the hash."""
    await superuser_conn.execute(
        f"ALTER TABLE users ADD CONSTRAINT ws14_f1_refused CHECK (password_hash <> '{REFUSED}') NOT VALID")
    try:
        yield
    finally:
        await superuser_conn.execute("ALTER TABLE users DROP CONSTRAINT ws14_f1_refused")


async def test_ws14_f1_a_failed_write_inside_the_transaction_leaves_the_link_usable(
        env, refused_hash, cpm_default) -> None:
    role = await cpm_default.fetchrow("SELECT rolname, rolsuper, rolbypassrls FROM pg_roles WHERE rolname = current_user")
    assert tuple(role) == ("solace_app", False, False)

    with structlog.testing.capture_logs() as logs:
        failed = await env.svc.complete_account_setup(env.link, REFUSED)
    assert failed.error_code == "CHANGE_FAILED"
    assert await env.stored("password_hash") == (OLD,) and await env.used() is False
    assert "account_setup_failed" in [entry["event"] for entry in logs]
    assert "CheckViolationError" in repr(logs)  # the write itself failed, and an operator can see why
    for secret in (env.link, REFUSED):
        assert secret not in repr(failed) and secret not in repr(logs)

    assert (await env.svc.complete_account_setup(env.link, NEW)).success
    assert await env.stored("password_hash") == (NEW,) and await env.used() is True
    assert (await env.svc.complete_account_setup(env.link, "other")).error_code == "INVALID_TOKEN"
    assert await env.stored("password_hash") == (NEW,)


async def test_ws14_f1_a_write_that_stores_nothing_is_a_failure_and_leaves_the_link_usable(env, superuser_conn) -> None:
    await superuser_conn.execute("""
        CREATE FUNCTION ws14_f1_skip() RETURNS trigger LANGUAGE plpgsql AS 'BEGIN RETURN NULL; END';
        CREATE TRIGGER ws14_f1_skip BEFORE UPDATE ON users FOR EACH ROW EXECUTE FUNCTION ws14_f1_skip();
    """)
    try:
        failed = await env.svc.complete_account_setup(env.link, NEW)
    finally:
        await superuser_conn.execute("DROP TRIGGER ws14_f1_skip ON users; DROP FUNCTION ws14_f1_skip()")
    assert failed.error_code == "CHANGE_FAILED"
    assert await env.stored("password_hash") == (OLD,) and await env.used() is False
    assert (await env.svc.complete_account_setup(env.link, NEW)).success


@pytest.mark.parametrize("bad", [REFUSED, REFUSED.encode()], ids=["refused-by-postgres", "refused-by-the-driver"])
async def test_ws14_f1_the_stores_exception_quotes_neither_the_token_nor_the_hash(us, env, refused_hash, bad) -> None:
    roles = us.mod("domain.service").PRIVILEGED_ROLES
    with pytest.raises(us.mod("infrastructure.repository").RepositoryError) as raised:
        await env.tokens.complete_account_setup(env.link, bad, roles=roles, user_repository=env.users)
    shown = "".join(traceback.format_exception(raised.value)) + repr(raised.value)
    assert env.link not in shown and REFUSED not in shown
    assert await env.used() is False


async def _until_waiting(conn: asyncpg.Connection, work: asyncio.Future, count: int) -> None:
    """Return once ``count`` sessions wait for a lock."""
    try:
        async with asyncio.timeout(30):
            while await conn.fetchval("SELECT count(DISTINCT pid) FROM pg_locks WHERE NOT granted") < count:
                await asyncio.sleep(0.02)
    except BaseException:
        work.cancel()
        raise


async def test_ws14_f1_of_parallel_submissions_one_wins_and_the_password_is_its_own(env, superuser_conn) -> None:
    async with superuser_conn.transaction():  # holds the account until all five have read the unused token
        await superuser_conn.execute("SELECT 1 FROM users WHERE id = $1 FOR UPDATE", env.uid)
        submissions = asyncio.gather(*(env.svc.complete_account_setup(env.link, f"{NEW}-{i}") for i in range(5)))
        await _until_waiting(superuser_conn, submissions, 5)
    results = await submissions
    winners = [i for i, result in enumerate(results) if result.success]
    assert len(winners) == 1
    assert [r.error_code for r in results if not r.success] == ["INVALID_TOKEN"] * 4
    assert await env.stored("password_hash") == (f"{NEW}-{winners[0]}",)


async def _setup_during(env, conn: asyncpg.Connection, change: str):
    """Submit the link while ``change`` is written but not committed, and commit once the submission waits for it."""
    async with conn.transaction():
        await conn.execute(f"UPDATE users SET {change} WHERE id = $1", env.uid)  # noqa: S608
        submission = asyncio.create_task(env.svc.complete_account_setup(env.link, NEW))
        await _until_waiting(conn, submission, 1)
    return await submission


async def test_ws14_f1_an_on_call_change_made_during_the_setup_is_kept(env, superuser_conn) -> None:
    (before,) = await env.stored("updated_at")
    result = await _setup_during(env, superuser_conn, "is_on_call = true, is_backup = true, phone_number = '+15555550123'")
    assert result.success and await env.used() is True
    assert await env.stored("password_hash", "is_on_call", "is_backup", "phone_number") == (
        NEW, True, True, "+15555550123")
    assert (await env.stored("updated_at"))[0] > before


@pytest.mark.parametrize("change", ["status = 'suspended'", "role = 'user'", "deleted_at = now(), status = 'inactive'"],
                         ids=["suspended", "patient", "deleted"])
async def test_ws14_f1_an_account_taken_away_during_the_setup_gets_no_password(env, superuser_conn, change) -> None:
    result = await _setup_during(env, superuser_conn, change)
    assert result.error_code == "INVALID_TOKEN"
    assert await env.stored("password_hash") == (OLD,) and await env.used() is False
    status, role, deleted_at = await env.stored("status", "role", "deleted_at")
    assert (status, role, deleted_at is None) != ("active", "clinician", True)


@pytest.mark.parametrize("change", [
    {"role": "user"}, {"status": "suspended"}, {"deleted_at": datetime.now(UTC)},
], ids=["patient", "suspended", "deleted"])
async def test_ws14_f1_a_refused_account_gets_no_password_and_keeps_its_link(env, superuser_conn, change) -> None:
    ((column, value),) = change.items()
    (allowed,) = await env.stored(column)
    await superuser_conn.execute(f"UPDATE users SET {column} = $2 WHERE id = $1", env.uid, value)  # noqa: S608
    with structlog.testing.capture_logs() as logs:
        refused = await env.svc.complete_account_setup(env.link, NEW)
    assert (refused.success, refused.error_code) == (False, "INVALID_TOKEN")
    assert await env.stored("password_hash") == (OLD,)
    assert {"account_setup_refused"} == {entry["event"] for entry in logs}
    assert env.link not in repr(logs) and NEW not in repr(logs)

    await superuser_conn.execute(f"UPDATE users SET {column} = $2 WHERE id = $1", env.uid, allowed)  # noqa: S608
    assert (await env.svc.complete_account_setup(env.link, NEW)).success


@pytest.mark.parametrize("case", ["unknown", "expired", "other-purpose"])
async def test_ws14_f1_a_token_that_is_not_a_live_setup_link_sets_no_password(env, superuser_conn, case) -> None:
    token = env.link
    if case == "unknown":
        token = "not-a-token"
    elif case == "expired":
        await superuser_conn.execute("UPDATE account_tokens SET expires_at = now() WHERE user_id = $1", env.uid)
    else:
        token = await env.tokens.issue(env.uid, "email_verification", timedelta(hours=1))
    assert (await env.svc.complete_account_setup(token, NEW)).error_code == "INVALID_TOKEN"
    assert await env.stored("password_hash") == (OLD,) and await env.used() is False
    if case == "other-purpose":
        assert await env.tokens.consume(token, "email_verification") == env.uid  # and it was not used up
