"""tests/realinfra/identity-auth-mfa/test_mvp_347_auth_audit_rows.py
MVP-347 on the migrated schema: a login writes an audit_events row with no PHI and the chain verifies.

A private database: other suites write to the shared one with their own keys, and this chain must verify as a whole.
"""
from __future__ import annotations

import asyncio
import json
from uuid import uuid4

import asyncpg
import pytest
import pytest_asyncio
from identity_testkit import (
    PASSWORD,
    GoogleIdentity,
    PostgresAccountTokenRepository,
    PostgresErasureRequestRepository,
    PostgresUserPreferencesRepository,
    PostgresUserRepository,
    bearer,
    build_identity_app,
    claims,
    client_for,
    enable_google_oauth,
    google_sign_in,
    login,
    reauth_headers,
    seed_user,
)

from solace_security import audit_runtime

pytestmark = [pytest.mark.realinfra, pytest.mark.integration, pytest.mark.asyncio(loop_scope="session")]
LOGIN = "/api/v1/auth/login"
WRONG = "Wrong-Horse-1"


@pytest_asyncio.fixture(scope="module", loop_scope="session")
async def db(pg_migrated):
    return await pg_migrated.create_database(f"audit347_{uuid4().hex[:8]}")


@pytest_asyncio.fixture(loop_scope="session")
async def rows(db, monkeypatch, tmp_path):
    """``await rows()``: what this test wrote, in the order of the chain. The trail is configured until the test ends."""
    monkeypatch.chdir(tmp_path)  # the audit settings read a .env from the working directory
    monkeypatch.setenv("AUDIT_HMAC_KEY", "k" * 40)
    monkeypatch.setenv("AUDIT_HMAC_RETIRED_KEYS_JSON", "[]")
    audit_runtime.reset_audit_runtime()
    su = await asyncpg.connect(db.dsn_superuser, timeout=30)
    before = await su.fetchval("SELECT coalesce(max(chain_seq), 0) FROM audit_events")

    async def read() -> list[dict]:
        found = await su.fetch(
            "SELECT event_type, outcome, action, actor_id, resource_type, resource_id, subject_user_id::text AS subject,"
            " writer_service, request_id, details::text AS details FROM audit_events WHERE chain_seq > $1"
            " ORDER BY chain_seq", before)
        return [{**row, "details": json.loads(row["details"])} for row in found]

    try:
        await audit_runtime.configure_service_audit("user-service", db.app_pool)
        yield read
    finally:
        audit_runtime.reset_audit_runtime()
        await su.close()


async def test_mvp_347_login_writes_a_verifiable_audit_row(rows):
    app, state = build_identity_app()
    user = await seed_user(state)
    async with client_for(app) as c:
        tokens = await login(c)
    (row,) = await rows()
    assert (row["event_type"], row["subject"], row["writer_service"]) == (
        "auth_login_succeeded", str(user.user_id), "user-service")
    assert row["details"] == {"sid": claims(tokens["access_token"])["sid"], "amr": "pwd", "mfa": False}
    assert "alice@example.com" not in repr(row) and row["request_id"]
    assert (await audit_runtime.verify_chain()).ok is True


async def test_mvp_347_parallel_guessing_on_postgres_is_one_lockout_and_a_failed_session_is_an_error(rows, monkeypatch):
    async def down(**kwargs):
        raise ConnectionError("synthetic-secret")

    app, state = build_identity_app()
    users = PostgresUserRepository()
    state.user_repository = users
    state.user_service = type(state.user_service)(
        user_repository=users, preferences_repository=PostgresUserPreferencesRepository(),
        password_service=state.password_service, account_token_repository=PostgresAccountTokenRepository())
    email = f"kim-{uuid4().hex[:8]}@example.com"
    await state.user_service.create_user(
        email=email, password_hash=state.password_service.hash_password(PASSWORD), display_name="Kim Synthetic",
        send_verification_email=False)

    def found_of(found, event) -> list[tuple]:
        return [(r["outcome"], r["details"].get("reason_code")) for r in found if r["event_type"] == event]

    async with client_for(app) as c:
        with monkeypatch.context() as patch:
            patch.setattr(state.session_manager, "create_session", down)
            assert (await c.post(LOGIN, json={"email": email, "password": PASSWORD})).status_code == 503
        assert found_of(await rows(), "auth_login_failed") == [("error", "session_unavailable")]
        first, *_ = [await login(c, email=email) for _ in range(6)]
        pushed_out = [r for r in await rows() if r["event_type"] == "auth_token_revoked"]
        assert [(r["resource_id"], r["details"]["reason_code"]) for r in pushed_out] == [
            (claims(first["access_token"])["sid"], "session_limit")]
        answers = await asyncio.gather(
            *(c.post(LOGIN, json={"email": email, "password": WRONG}) for _ in range(8)))
        assert {r.status_code for r in answers} == {401}
    found = await rows()
    assert found_of(found, "auth_lockout") == [("failure", "bad_password")]
    assert found_of(found, "auth_login_failed")[1:] == [("failure", "bad_password")] * 7
    assert (await audit_runtime.verify_chain()).ok is True


async def test_mvp_347_the_life_of_an_account_on_postgres_is_one_verifiable_story(pg_migrated, rows):
    """Every row arrives as the unprivileged role, whole: nothing dropped, redacted or out of order."""

    class Plane:
        async def publish(self, event, *, conn=None) -> None:
            return None

    app, state = build_identity_app()
    users = PostgresUserRepository()
    state.user_repository = users
    state.user_service = type(state.user_service)(
        user_repository=users, preferences_repository=PostgresUserPreferencesRepository(),
        password_service=state.password_service, account_token_repository=PostgresAccountTokenRepository(),
        erasure_request_repository=PostgresErasureRequestRepository(), event_plane=Plane(),
        oauth_account_repository=state.oauth_account_repository)  # the callback's own store, as in ``main``
    enable_google_oauth(state, identity=GoogleIdentity(f"g-{uuid4()}", f"g-{uuid4().hex[:8]}@example.com", True))
    email = f"pat-{uuid4().hex[:8]}@example.com"
    created = await state.user_service.create_user(
        email=email, password_hash=state.password_service.hash_password(PASSWORD), display_name="Pat Synthetic",
        send_verification_email=False)
    uid = str(created.user.user_id)

    async with client_for(app) as c:
        await c.post(LOGIN, json={"email": f"ghost-{email}", "password": WRONG})
        tokens = await login(c, email=email)
        await c.post("/api/v1/auth/refresh", json={"refresh_token": tokens["refresh_token"]})
        for _ in range(5):
            await c.post(LOGIN, json={"email": email, "password": WRONG})
        await c.post(LOGIN, json={"email": email, "password": PASSWORD})
        deleted = await c.delete("/api/v1/users/me", headers=await reauth_headers(c, tokens))
        google = (await google_sign_in(c)).json()
        await c.post("/api/v1/auth/logout", headers=bearer(google["access_token"]))

    found = await rows()
    assert [(r["event_type"], r["outcome"], r["details"].get("reason_code")) for r in found] == [
        ("auth_login_failed", "failure", "unknown_account"),
        ("auth_login_succeeded", "success", None),
        ("auth_token_refreshed", "success", None),
        *[("auth_login_failed", "failure", "bad_password")] * 4,
        ("auth_lockout", "failure", "bad_password"),
        ("auth_login_failed", "denied", "account_unavailable"),
        ("account_deleted", "success", None),
        ("account_deleted", "success", None),
        ("auth_oauth_login", "success", None),
        ("auth_logout", "success", None),
    ]
    assert found[0]["actor_id"] == "anonymous" and found[0]["resource_id"].startswith("emailhash:")
    assert len(found[0]["resource_id"]) == 74
    assert {r["subject"] for r in found[1:11]} == {uid}
    by_service, by_route = found[9:11]
    assert (by_service["action"], by_route["action"]) == ("delete_user", "DELETE /api/v1/users/me")
    assert {r["details"]["erasure_request_id"] for r in (by_service, by_route)} == {deleted.json()["erasure_request_id"]}
    assert "@" not in repr(found) and "Pat Synthetic" not in repr(found) and "[REDACTED]" not in repr(found)
    result = await audit_runtime.verify_chain()
    assert result.ok is True and result.checked >= len(found)
