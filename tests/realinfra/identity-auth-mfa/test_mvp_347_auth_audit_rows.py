"""tests/realinfra/identity-auth-mfa/test_mvp_347_auth_audit_rows.py
MVP-347 on the migrated schema: a login writes an audit_events row with no PHI and the chain verifies.

A private database: other suites write to the shared one with their own keys, and this chain must verify as a whole.
"""
from __future__ import annotations

import asyncio
import json
import time
from datetime import timedelta
from uuid import uuid4

import asyncpg
import jwt
import pytest
import pytest_asyncio
from identity_testkit import (
    PASSWORD,
    SECRET,
    GoogleIdentity,
    PostgresAccountTokenRepository,
    PostgresErasureRequestRepository,
    PostgresUserPreferencesRepository,
    PostgresUserRepository,
    api_router,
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

from solace_security import audit_runtime, middleware
from solace_security.auth import AuthSettings, InMemoryTokenBlacklist, JWTManager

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
        # Every guess has read the open account before the first one is counted, or a late one is the last case below.
        verify, all_read = state.password_service.verify_password_async, asyncio.Barrier(8)

        async def verify_together(*args):
            async with asyncio.timeout(30):
                await all_read.wait()
            return await verify(*args)

        with monkeypatch.context() as patch:
            patch.setattr(state.password_service, "verify_password_async", verify_together)
            answers = await asyncio.gather(
                *(c.post(LOGIN, json={"email": email, "password": WRONG}) for _ in range(8)))
        assert {r.status_code for r in answers} == {401}
        found = await rows()
        assert found_of(found, "auth_lockout") == [("failure", "bad_password")]
        assert found_of(found, "auth_login_failed")[1:] == [("failure", "bad_password")] * 7
        locked = await users.get_by_email(email)
        assert locked.is_locked() and locked.login_attempts == 5
        # A guess that finds the account locked is refused for that, and its password is not checked (WS-08.14).
        assert (await c.post(LOGIN, json={"email": email, "password": WRONG})).status_code == 401
    found = await rows()
    assert found_of(found, "auth_lockout") == [("failure", "bad_password")]
    assert found_of(found, "auth_login_failed")[8:] == [("denied", "account_unavailable")]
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
        ("security_event", "success", "account_created"),  # the first Google sign-in makes the account (WS-13.F6)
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


async def test_ws13_f5_an_account_from_registration_to_a_deletion_that_first_stops_half_way(pg_migrated, rows, monkeypatch):
    """A registration, a verified address, a changed profile, a partial and a whole deletion, and the look at its state."""

    class Plane:
        down = True

        async def publish(self, event, *, conn=None) -> None:
            if self.down:
                raise ConnectionError("synthetic")

    manager = JWTManager(AuthSettings(secret_key=SECRET), token_blacklist=InMemoryTokenBlacklist())
    monkeypatch.setattr(middleware, "_get_jwt_manager", lambda: manager)
    app, state = build_identity_app()
    app.include_router(api_router, prefix="/api/v1")
    users, tokens_repo, plane = PostgresUserRepository(), PostgresAccountTokenRepository(), Plane()
    state.user_repository = users
    state.user_service = type(state.user_service)(
        user_repository=users, preferences_repository=PostgresUserPreferencesRepository(),
        password_service=state.password_service, account_token_repository=tokens_repo,
        erasure_request_repository=PostgresErasureRequestRepository(), event_plane=plane)
    email, admin = f"lee-{uuid4().hex[:8]}@example.com", str(uuid4())
    register, verify, me = "/api/v1/auth/register", "/api/v1/auth/verify-email", "/api/v1/users/me"

    async with client_for(app) as c:
        for _ in range(2):  # the second one finds the address taken
            answer = await c.post(register, json={"email": email, "password": PASSWORD, "display_name": "Lee Synthetic"})
            assert answer.status_code == 202
        uid = str((await users.get_by_email(email)).user_id)
        link = await tokens_repo.issue((await users.get_by_email(email)).user_id, "email_verification", timedelta(hours=1))
        assert [(await c.post(verify, json={"token": link})).status_code for _ in range(2)] == [204, 400]
        tokens = await login(c, email=email)
        changed = await c.put(me, json={"bio": "synthetic words"}, headers=bearer(tokens["access_token"]))
        assert changed.status_code == 200
        assert (await c.delete(me, headers=await reauth_headers(c, tokens))).status_code == 503
        plane.down = False
        deleted = await c.delete(me, headers=await reauth_headers(c, tokens))
        assert deleted.status_code == 202
        now = int(time.time())
        staff = jwt.encode({"sub": admin, "type": "access", "jti": str(uuid4()), "iat": now, "exp": now + 600,
                            "iss": "solace-ai", "aud": "solace-ai-api", "roles": ["admin"], "mfa": True,
                            "amr": ["pwd", "otp"]}, SECRET, algorithm="HS256")
        state_of_it = await c.get(f"/api/v1/admin/erasure-requests/{deleted.json()['erasure_request_id']}",
                                  headers=bearer(staff))
        assert state_of_it.status_code == 200

    found = await rows()
    assert [(r["event_type"], r["outcome"], r["details"].get("reason_code"), r["actor_id"], r["subject"]) for r in found] == [
        ("security_event", "success", "account_created", uid, uid),
        ("security_event", "denied", "address_not_available", "anonymous", None),
        ("security_event", "success", "email_verified", uid, uid),
        ("auth_login_failed", "denied", "email_verification_refused", "anonymous", None),
        ("auth_login_succeeded", "success", None, uid, uid),
        ("phi_write", "success", None, uid, uid),
        ("account_deleted", "partial", "last_step_failed", uid, uid),
        ("account_deleted", "success", None, uid, uid),
        ("account_deleted", "success", None, uid, uid),
        ("phi_read", "success", None, admin, uid),
    ]
    assert not [text for text in ("@", "Lee Synthetic", "synthetic words", link, "[REDACTED]") if text in repr(found)]
    result = await audit_runtime.verify_chain()
    assert result.ok is True and result.checked >= len(found)
