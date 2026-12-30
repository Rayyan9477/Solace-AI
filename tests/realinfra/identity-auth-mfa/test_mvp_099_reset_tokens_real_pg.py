"""tests/realinfra/identity-auth-mfa/test_mvp_099_reset_tokens_real_pg.py
MVP-099 on the migrated schema as solace_app: single use under concurrency, expiry by database time, hash at rest."""
from __future__ import annotations

import asyncio
import hashlib
from datetime import datetime, timedelta, timezone
from uuid import uuid4

import asyncpg
import pytest
import pytest_asyncio
from identity_testkit import (
    PASSWORD,
    AccountStatus,
    EntityNotFoundError,
    PasswordResetService,
    PostgresAccountTokenRepository,
    PostgresErasureRequestRepository,
    PostgresMFARepository,
    PostgresOAuthAccountRepository,
    PostgresPasswordResetTokenStore,
    PostgresUserPreferencesRepository,
    PostgresUserRepository,
    RecordingResetMailer,
    RepositoryError,
    UserRole,
    build_identity_app,
    client_for,
    login,
    seed_totp,
    seed_user,
)

from solace_common.request_context import get_current_user_id
from solace_security.phi_codec import get_phi_codec, reset_phi_codec

pytestmark = [pytest.mark.realinfra, pytest.mark.integration]
NEW = "Brand-New-Horse-3"
HALF_AN_HOUR = timedelta(minutes=30)


@pytest.fixture(autouse=True)
def codec(monkeypatch):
    monkeypatch.setenv("ENCRYPTION_MASTER_KEY", "ab" * 32)
    monkeypatch.setenv("ENCRYPTION_SEARCH_HASH_SALT", "synthetic-salt-for-tests-only-32b")
    monkeypatch.setenv("ENCRYPTION_KEY_ID", "k1")
    reset_phi_codec()
    yield get_phi_codec()
    reset_phi_codec()


@pytest_asyncio.fixture(loop_scope="session")
async def su(pg_migrated):
    conn = await asyncpg.connect(pg_migrated.dsn_superuser)
    try:
        yield conn
    finally:
        await conn.close()


def _hash(token: str) -> str:
    return hashlib.sha256(token.encode()).hexdigest()


async def _issued(user_id, *, ttl: timedelta = HALF_AN_HOUR) -> str:
    """The hash of a new token of the user."""
    token_hash = _hash(uuid4().hex)
    await PostgresPasswordResetTokenStore().issue(user_id, token_hash, datetime.now(timezone.utc) + ttl)
    return token_hash


async def _complete(token_hash: str, new_hash: str = "new-hash"):
    """The user, or None if the token is refused."""
    done = await PostgresPasswordResetTokenStore().complete_reset(
        token_hash, new_hash, user_repository=PostgresUserRepository(),
        oauth_account_repository=PostgresOAuthAccountRepository(), mfa_repository=PostgresMFARepository())
    return None if done is None else done[0]


async def _user(su, insert_minimal_user, **columns):
    """A user with these columns; an account is active unless they say something else."""
    user_id = await insert_minimal_user(su)
    for name, value in {"status": "active", **columns}.items():
        await su.execute(f"UPDATE users SET {name} = $2 WHERE id = $1", user_id, value)  # noqa: S608
    return user_id


async def _row(su, user_id) -> dict:
    return dict(await su.fetchrow("SELECT * FROM users WHERE id = $1", user_id))


async def _is_waiting(task: asyncio.Task) -> bool:
    done, _ = await asyncio.wait({task}, timeout=1.0)
    return not done


async def _finalize(user_id, local_stores: dict, publish=None) -> bool:
    async def _nothing(conn) -> None:
        return None

    return await PostgresErasureRequestRepository().finalize(
        user_id, request_id=uuid4(), reason="user_request", local_stores=local_stores,
        expected_services=("memory-service",), publish=publish or _nothing, user_repository=PostgresUserRepository())


async def test_mvp_099_postgres_reset_tokens_are_single_use_and_expire(pg_migrated, insert_minimal_user):
    su = await asyncpg.connect(pg_migrated.dsn_superuser)
    try:
        user_id = await insert_minimal_user(su)
        store = PostgresPasswordResetTokenStore()
        live, dead = hashlib.sha256(b"live-token").hexdigest(), hashlib.sha256(b"dead-token").hexdigest()
        await store.issue(user_id, dead, datetime.now(timezone.utc) - timedelta(seconds=1))
        assert await store.redeem(dead) is None  # expired, and not used up by a newer one yet
        await store.issue(user_id, live, datetime.now(timezone.utc) + timedelta(minutes=30))
        results = await asyncio.gather(*(store.redeem(live) for _ in range(5)))
        assert results.count(user_id) == 1 and results.count(None) == 4
        assert await store.redeem(dead) is None
        rows = await su.fetch("SELECT token_hash, used_at FROM password_reset_tokens WHERE user_id = $1", user_id)
        assert len(rows) == 2 and all(len(r["token_hash"]) == 64 and r["used_at"] is not None for r in rows)
        assert await store.delete_for_user(user_id) == 2
    finally:
        await su.close()


async def test_mvp_099_links_asked_for_at_once_leave_one_that_works(su, insert_minimal_user):
    user_id = await _user(su, insert_minimal_user)
    hashes = await asyncio.gather(*(_issued(user_id) for _ in range(5)))
    assert await su.fetchval(
        "SELECT count(*) FROM password_reset_tokens WHERE user_id = $1 AND used_at IS NULL", user_id) == 1
    assert [await _complete(one) for one in hashes].count(user_id) == 1


async def test_mvp_099_a_reset_changes_its_columns_and_ends_every_other_link(su, insert_minimal_user):
    user_id = await _user(su, insert_minimal_user, status="pending_verification", login_attempts=5, email_verified=False,
                          locked_until=datetime.now(timezone.utc) + HALF_AN_HOUR, email_verification_token="legacy")
    other = await _user(su, insert_minimal_user)
    tokens = PostgresAccountTokenRepository()
    setup, others = await tokens.issue(user_id, "account_setup", HALF_AN_HOUR), await tokens.issue(other, "account_setup", HALF_AN_HOUR)
    token_hash, foreign = await _issued(user_id), await _issued(other)
    before = await _row(su, user_id)
    assert get_current_user_id() is None and await _complete(token_hash) == user_id
    after = await _row(su, user_id)
    assert {name for name in after if after[name] != before[name]} == {
        "password_hash", "login_attempts", "locked_until", "email_verified", "email_verification_token", "status", "updated_at"}
    assert (after["password_hash"], after["login_attempts"], after["status"]) == ("new-hash", 0, "active")
    assert await tokens.consume(setup, "account_setup") is None and await tokens.consume(others, "account_setup") == other
    assert (await _complete(token_hash), await _complete(foreign)) == (None, other)


@pytest.mark.parametrize("status", ["suspended", "inactive"])
async def test_mvp_099_a_stopped_account_keeps_its_status(su, insert_minimal_user, status):
    user_id = await _user(su, insert_minimal_user, status=status)
    assert await _complete(await _issued(user_id)) == user_id
    assert (await _row(su, user_id))["status"] == status


async def test_mvp_099_an_expired_link_and_one_of_an_ended_account_change_nothing(su, insert_minimal_user):
    late, ended = await _user(su, insert_minimal_user), await _user(su, insert_minimal_user)
    old, gone = await _issued(late, ttl=timedelta(seconds=-1)), await _issued(ended)
    await su.execute("UPDATE users SET deleted_at = now() WHERE id = $1", ended)
    rows = [await _row(su, late), await _row(su, ended)]
    assert (await _complete(old), await _complete(gone), await _complete(_hash("never"))) == (None,) * 3
    assert [await _row(su, late), await _row(su, ended)] == rows


@pytest.mark.parametrize("table, right", [("users", "UPDATE"), ("account_tokens", "UPDATE")])
async def test_mvp_099_a_write_that_fails_leaves_the_link_good_and_quotes_nothing(su, insert_minimal_user, table, right):
    user_id = await _user(su, insert_minimal_user)
    token_hash, before = await _issued(user_id), await _row(su, user_id)
    await su.execute(f"REVOKE {right} ON {table} FROM solace_app")
    try:
        with pytest.raises(RepositoryError) as failed:
            await _complete(token_hash, "the-new-hash")
    finally:
        await su.execute(f"GRANT {right} ON {table} TO solace_app")
    assert failed.value.__cause__ is None and "the-new-hash" not in str(failed.value) and token_hash not in str(failed.value)
    assert await _row(su, user_id) == before
    assert await _complete(token_hash) == user_id


async def test_mvp_099_of_parallel_resets_with_one_link_one_wins(su, insert_minimal_user):
    user_id = await _user(su, insert_minimal_user)
    token_hash = await _issued(user_id)
    results = await asyncio.gather(*(_complete(token_hash, f"hash-{i}") for i in range(5)))
    assert sorted(map(str, results)) == sorted([str(user_id)] + ["None"] * 4)
    assert (await _row(su, user_id))["password_hash"] == f"hash-{results.index(user_id)}"


async def test_mvp_099_a_reset_that_waited_for_the_account_does_not_use_the_link_again(su, insert_minimal_user):
    """Both have found the unused token before either may go on."""
    user_id = await _user(su, insert_minimal_user)
    token_hash = await _issued(user_id)
    async with su.transaction():
        await su.execute("SELECT 1 FROM users WHERE id = $1 FOR UPDATE", user_id)
        both = [asyncio.create_task(_complete(token_hash, f"hash-{i}")) for i in range(2)]
        assert [await _is_waiting(one) for one in both] == [True, True]
    results = await asyncio.wait_for(asyncio.gather(*both), 10)
    assert sorted(map(str, results)) == sorted([str(user_id), "None"])
    assert (await _row(su, user_id))["password_hash"] == f"hash-{results.index(user_id)}"


async def test_mvp_099_revoke_ends_the_unused_links_of_this_user_only(su, insert_minimal_user):
    user_id, other = await _user(su, insert_minimal_user), await _user(su, insert_minimal_user)
    mine, foreign = await _issued(user_id), await _issued(other)
    store = PostgresPasswordResetTokenStore()
    assert (await store.revoke(user_id), await store.revoke(user_id)) == (1, 0)
    assert (await _complete(mine), await _complete(foreign)) == (None, other)


# --- The end of the account ---


async def test_mvp_099_an_ended_or_unknown_account_gets_no_token(su, insert_minimal_user):
    user_id = await _user(su, insert_minimal_user)
    assert await _finalize(user_id, {})
    for gone in (user_id, uuid4()):
        with pytest.raises(EntityNotFoundError):
            await _issued(gone)
    assert await su.fetchval("SELECT count(*) FROM password_reset_tokens WHERE user_id = $1", user_id) == 0


async def test_mvp_099_a_link_stored_since_the_store_erase_goes_with_the_account(su, insert_minimal_user):
    user_id, other, stores = await _user(su, insert_minimal_user), await _user(su, insert_minimal_user), {}
    await _issued(user_id)
    foreign = await _issued(other)
    assert await _finalize(user_id, stores) and stores["identity_reset_tokens"] == 1
    assert await su.fetchval("SELECT count(*) FROM password_reset_tokens WHERE user_id = $1", user_id) == 0
    assert await _complete(foreign) == other


@pytest.mark.parametrize("write", ["issue", "reset"])
async def test_mvp_099_a_write_during_the_deletion_waits_and_then_stores_nothing(su, insert_minimal_user, write):
    user_id, late = await _user(su, insert_minimal_user), []
    token_hash = await _issued(user_id)

    async def _publish(conn) -> None:  # the account is anonymised here, and not committed
        late.append(asyncio.create_task(_issued(user_id) if write == "issue" else _complete(token_hash)))
        assert await _is_waiting(late[0])

    assert await _finalize(user_id, {}, _publish)
    if write == "issue":
        with pytest.raises(EntityNotFoundError):
            await asyncio.wait_for(late[0], 10)
    else:
        assert await asyncio.wait_for(late[0], 10) is None
    assert (await _row(su, user_id))["password_hash"] == "DELETED"
    assert await su.fetchval("SELECT count(*) FROM password_reset_tokens WHERE user_id = $1", user_id) == 0


# --- The routes on the Postgres stores ---


@pytest.mark.parametrize("enrolled", [False, True])
async def test_mvp_099_a_locked_out_clinician_gets_back_in_by_email(su, enrolled):
    users, store, mailer = PostgresUserRepository(), PostgresPasswordResetTokenStore(), RecordingResetMailer()
    app, state = build_identity_app(
        user_repository=users, preferences_repository=PostgresUserPreferencesRepository(), reset_store=store, reset_mailer=mailer,
        oauth_account_repository=PostgresOAuthAccountRepository())
    state.user_service._user_repo = users
    assert isinstance(state.password_reset, PasswordResetService) and state.password_reset._users is users
    email = f"doc-{uuid4().hex[:8]}@example.com"
    user = await seed_user(state, email=email, role=UserRole.CLINICIAN if enrolled else UserRole.USER,
                           status=AccountStatus.ACTIVE)
    if enrolled:
        await seed_totp(state, user)
    base = "/api/v1/auth"
    async with client_for(app) as c:
        for _ in range(5):
            await c.post(f"{base}/login", json={"email": email, "password": "Wrong-Horse-1"})
        assert (await c.post(f"{base}/login", json={"email": email, "password": PASSWORD})).status_code == 401
        assert (await c.post(f"{base}/password/forgot", json={"email": email})).status_code == 202
        [(to, token, minutes)] = mailer.sent
        assert (to, minutes) == (email, 30)
        assert await su.fetchval("SELECT token_hash FROM password_reset_tokens WHERE user_id = $1", user.user_id) == _hash(token)
        answers = [await c.post(f"{base}/password/reset", json={"token": token, "new_password": NEW}) for _ in range(2)]
        assert [r.status_code for r in answers] == [200, 400]
        if enrolled:
            again = (await c.post(f"{base}/login", json={"email": email, "password": NEW})).json()
            assert again["mfa_required"] is True and "access_token" not in again
        else:
            await login(c, email=email, password=NEW)
