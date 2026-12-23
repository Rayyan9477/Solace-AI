"""MVP-230: account tokens are stored hashed and consumed exactly once, never after expiry."""
from __future__ import annotations

import asyncio
import hashlib
from datetime import timedelta
from uuid import uuid4

import pytest

pytestmark = [pytest.mark.realinfra, pytest.mark.integration]


async def test_mvp_230_token_is_hashed_and_consumed_once_under_concurrency(us, cpm_default, superuser_conn, seed_user) -> None:
    uid = await seed_user()
    tokens = us.mod("infrastructure.postgres_repository").PostgresAccountTokenRepository()
    raw = await tokens.issue(uid, "email_verification", timedelta(hours=24))
    stored = await superuser_conn.fetchrow("SELECT token_hash FROM account_tokens WHERE user_id = $1", uid)
    assert stored["token_hash"] == hashlib.sha256(raw.encode()).hexdigest()
    results = await asyncio.gather(*(tokens.consume(raw, "email_verification") for _ in range(5)))
    assert results.count(uid) == 1 and results.count(None) == 4
    assert await tokens.consume(raw, "account_setup") is None


async def test_mvp_230_expired_token_is_refused(us, cpm_default, superuser_conn, seed_user) -> None:
    uid = await seed_user()
    tokens = us.mod("infrastructure.postgres_repository").PostgresAccountTokenRepository()
    raw = await tokens.issue(uid, "email_verification", timedelta(hours=24))
    await superuser_conn.execute("UPDATE account_tokens SET expires_at = now() - interval '1 second' WHERE user_id = $1", uid)
    assert await tokens.consume(raw, "email_verification") is None


@pytest.mark.parametrize(("purpose", "hours"), [("email_verification", 24), ("account_setup", 72)])
async def test_mvp_230_the_stored_expiry_is_exactly_the_ttl(us, cpm_default, superuser_conn, seed_user, purpose, hours) -> None:
    uid, ttl = await seed_user(), timedelta(hours=hours)
    tokens = us.mod("infrastructure.postgres_repository").PostgresAccountTokenRepository()
    await tokens.issue(uid, purpose, ttl)
    row = await superuser_conn.fetchrow(
        "SELECT expires_at - created_at AS lifetime, expires_at - now() AS remaining FROM account_tokens WHERE user_id = $1", uid)
    assert row["lifetime"] == ttl
    assert ttl - timedelta(minutes=5) < row["remaining"] <= ttl  # counted from the database clock, not only from created_at


# --- Beyond the brief's block: the rest of the repository contract on the real table, as solace_app ---


async def test_mvp_230_a_token_of_another_user_is_refused_and_left_unconsumed(us, cpm_default, seed_user) -> None:
    owner, other = await seed_user(), await seed_user()
    tokens = us.mod("infrastructure.postgres_repository").PostgresAccountTokenRepository()
    raw = await tokens.issue(owner, "email_verification", timedelta(hours=24))
    assert await tokens.consume(raw, "email_verification", user_id=other) is None
    assert await tokens.consume(raw, "account_setup", user_id=owner) is None
    assert await tokens.consume(raw, "email_verification", user_id=owner) == owner
    assert await tokens.consume(raw, "email_verification", user_id=owner) is None


async def test_mvp_230_revoke_and_delete_touch_only_their_rows(us, cpm_default, superuser_conn, seed_user) -> None:
    uid, other = await seed_user(), await seed_user()
    tokens = us.mod("infrastructure.postgres_repository").PostgresAccountTokenRepository()
    first, second = [await tokens.issue(uid, "email_verification", timedelta(hours=24)) for _ in range(2)]
    setup = await tokens.issue(uid, "account_setup", timedelta(hours=72))
    kept = await tokens.issue(other, "email_verification", timedelta(hours=24))
    assert await tokens.consume(first, "email_verification") == uid
    assert await tokens.revoke(uid, "email_verification") == 1  # the used one is not revoked again
    assert await tokens.consume(second, "email_verification") is None
    assert await tokens.consume(setup, "account_setup") == uid
    assert await tokens.delete_for_user(uid) == 3
    assert await superuser_conn.fetchval("SELECT count(*) FROM account_tokens WHERE user_id = $1", uid) == 0
    assert await tokens.consume(kept, "email_verification") == other


async def test_mvp_230_signup_then_verify_activates_the_account(us, cpm_default, superuser_conn) -> None:
    """The whole path on Postgres: no raw token is stored, and the emailed one verifies the account once."""
    repo, svc_mod = us.mod("infrastructure.postgres_repository"), us.mod("domain.service")
    svc = svc_mod.UserService(
        user_repository=repo.PostgresUserRepository(), preferences_repository=repo.PostgresUserPreferencesRepository(),
        account_token_repository=repo.PostgresAccountTokenRepository(),
        integration_settings=svc_mod.ServiceIntegrationSettings(notification_service_url="http://127.0.0.1:9"))
    sent: list[str] = []

    async def _capture(email, display_name, token, *, user_id):
        sent.append(token)
        return True

    svc._send_verification_email = _capture
    uid = (await svc.create_user(email=f"ver-{uuid4().hex[:8]}@test.invalid", password_hash="argon2-synthetic",
                                 display_name="Ver")).user.user_id
    query = "SELECT email_verified, status, email_verification_token FROM users WHERE id = $1"
    assert tuple(await superuser_conn.fetchrow(query, uid)) == (False, "pending_verification", None)
    lifetime = "SELECT expires_at - created_at FROM account_tokens WHERE user_id = $1 AND purpose = 'email_verification'"
    assert await superuser_conn.fetchval(lifetime, uid) == timedelta(hours=24)
    assert (await svc.verify_email(uid, sent[0])).success is True
    assert tuple(await superuser_conn.fetchrow(query, uid)) == (True, "active", None)
    assert (await svc.verify_email(None, sent[0])).error_code == "INVALID_TOKEN"
