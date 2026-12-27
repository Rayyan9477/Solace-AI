"""MVP-100: tokens carry the right consent claim on real Postgres, where nobody is signed in yet when it is read."""
from __future__ import annotations

import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from datetime import timedelta
from types import SimpleNamespace
from uuid import uuid4

import asyncpg
import httpx
import jwt
import pytest
from fastapi import FastAPI

from solace_common.request_context import acting_as_user, get_current_user_id
from solace_infrastructure.runtime import ServiceRuntimeSpec, create_service_app

pytestmark = [pytest.mark.realinfra, pytest.mark.integration]

LIVE = {"role": "user", "status": "active", "locale": "en-US", "email_verified": True}
PASSWORD = "Correct-Horse-9"  # synthetic
SECRET = "synthetic-signing-key-for-tests-only-32-chars"  # synthetic


def _service(us, **kwargs):
    repo = us.mod("infrastructure.postgres_repository")
    return us.mod("domain.service").UserService(
        user_repository=repo.PostgresUserRepository(), preferences_repository=repo.PostgresUserPreferencesRepository(),
        consent_repository=repo.PostgresConsentRepository(), **kwargs)


async def _record(us, svc, uid, *, granted: bool = True, only: str | None = None) -> None:
    with acting_as_user(uid):  # as the authenticated route does
        for consent in us.mod("domain.value_objects").REQUIRED_CONSENTS:
            if only in (None, consent.value):
                assert (await svc.record_consent(uid, consent, granted, "1.0")).success is True


async def test_mvp_100_the_claim_is_right_without_a_user_in_the_context(us, cpm_default, seed_user):
    svc, claim_for = _service(us), us.mod("auth").consent_claim_for
    owner, other = await seed_user(**LIVE), await seed_user(**LIVE)
    await _record(us, svc, owner)
    assert get_current_user_id() is None  # as at login, refresh and Google sign-in
    assert await claim_for(svc, owner) == {"ok": True, "version": "1.0"}
    assert await claim_for(svc, other) == {"ok": False, "version": "1.0"}  # the owner's rows never count for others
    assert get_current_user_id() is None
    await _record(us, svc, owner, granted=False, only="terms_of_service")
    assert await claim_for(svc, owner) == {"ok": False, "version": "1.0"}


async def test_mvp_100_a_read_that_waits_for_a_lock_does_not_hold_the_login(us, cpm_default, seed_user, pg_migrated):
    svc, claim_for = _service(us), us.mod("auth").consent_claim_for
    owner = await seed_user(**LIVE)
    await _record(us, svc, owner)
    locker = await asyncpg.connect(pg_migrated.dsn_superuser, timeout=30)
    try:
        async with locker.transaction():
            await locker.execute("LOCK TABLE consent_records IN ACCESS EXCLUSIVE MODE")
            started = time.monotonic()
            assert await claim_for(svc, owner) == {"ok": False, "version": "unknown"}
            assert time.monotonic() - started < 10
    finally:
        await locker.close()
    for _ in range(20):  # the pool is as good as before
        assert await claim_for(svc, owner) == {"ok": True, "version": "1.0"}


def _app(us) -> tuple[FastAPI, SimpleNamespace]:
    """The identity routes on Postgres; sessions and revocations in memory."""
    auth, tokens = us.mod("auth"), us.mod("infrastructure.jwt_service")
    passwords = us.mod("infrastructure.password_service")
    password_service = passwords.PasswordService(passwords.PasswordConfig(argon2_time_cost=1, argon2_memory_cost=8192))
    svc, blacklist = _service(us, password_service=password_service), tokens.InMemoryTokenBlacklist()
    sessions = auth.SessionManager(auth.SessionConfig(secret_key=SECRET))
    state = SimpleNamespace(
        user_service=svc, password_service=password_service, session_manager=sessions, token_blacklist=blacklist,
        user_repository=us.mod("infrastructure.postgres_repository").PostgresUserRepository(),
        jwt_service=tokens.JWTService(tokens.JWTConfig(secret_key=SECRET), blacklist=blacklist),
        session_revoker=auth.SessionRevoker(sessions, blacklist, access_token_ttl=timedelta(minutes=15)),
        mfa_service=us.mod("mfa").MFAService(us.mod("infrastructure.mfa_repository").PostgresMFARepository()),
        rotation_store=auth.InMemoryRefreshRotationStore(), increment_stat=lambda name: None)

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        yield

    app = create_service_app(ServiceRuntimeSpec(service_name="user-service", environment="test", edge=True),
                             lifespan=lifespan, routers=[(us.mod("api_auth").auth_router, "")], title="cns-test")
    app.state.service = state
    return app, state


async def test_mvp_100_login_and_refresh_carry_the_stored_consents(us, cpm_default, seed_user):
    app, state = _app(us)
    email = f"cns-{uuid4().hex[:12]}@example.com"
    uid = await seed_user(**LIVE, email=email, password_hash=state.password_service.hash_password(PASSWORD))
    await _record(us, state.user_service, uid)

    async def tokens(client, path, body) -> tuple[dict, dict]:
        response = await client.post(f"/api/v1/auth/{path}", json=body)
        assert response.status_code == 200, response.text
        return response.json(), jwt.decode(response.json()["access_token"], options={"verify_signature": False})

    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="https://auth.example") as c:
        pair, seen = await tokens(c, "login", {"email": email, "password": PASSWORD})
        assert seen["cns"] == {"ok": True, "version": "1.0"}
        await _record(us, state.user_service, uid, granted=False, only="data_processing")
        _, seen = await tokens(c, "refresh", {"refresh_token": pair["refresh_token"]})
        assert seen["cns"] == {"ok": False, "version": "1.0"}
