"""MVP-210: Argon2 runs off the event loop on every password route, on a bounded pool of its own."""
from __future__ import annotations

import asyncio
import contextvars
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import timedelta
from uuid import uuid4

import pytest
from identity_testkit import (
    FAST_PASSWORDS,
    PASSWORD,
    bearer,
    build_identity_app,
    build_identity_state,
    client_for,
    enable_google_oauth,
    google_sign_in,
    login,
    seed_user,
    ticks_during,
)
from structlog.testing import capture_logs

from src import api_auth
from src.api import router as users_router
from src.domain.value_objects import AccountStatus, UserRole
from src.infrastructure.oauth_google import GoogleIdentity
from src.infrastructure.password_service import PasswordConfig, PasswordService

NEW_PASSWORD = "Other-Horse-Battery-7"


class _SlowPasswords(PasswordService):
    """Every hash and verify holds its thread for 300 ms, like production Argon2 under load."""

    def __init__(self, config):
        super().__init__(config)
        self.calls: list[tuple[str, int]] = []

    def hash_password(self, password: str) -> str:
        self.calls.append(("hash", threading.get_ident()))
        time.sleep(0.3)
        return super().hash_password(password)

    def verify_password(self, password: str, password_hash: str):
        self.calls.append(("verify", threading.get_ident()))
        time.sleep(0.3)
        return super().verify_password(password, password_hash)


def _off_loop(passwords: _SlowPasswords) -> list[str]:
    """The operations that ran, after checking that none of them ran on the event loop's thread.

    A route with two operations would pass the tick count with only one of them off the loop.
    """
    assert [name for name, thread in passwords.calls if thread == threading.get_ident()] == []
    return sorted(name for name, _ in passwords.calls)


@pytest.fixture(autouse=True)
def _no_dummy_hash_yet(monkeypatch):
    monkeypatch.setattr(api_auth, "_DUMMY_PASSWORD_HASH", None)


@pytest.mark.parametrize("route,body,status,operations", [
    ("/api/v1/auth/login", {"email": "alice@example.com", "password": PASSWORD}, 200, ["verify"]),
    ("/api/v1/auth/login", {"email": "nobody@example.com", "password": PASSWORD}, 401, ["hash", "verify"]),
    ("/api/v1/auth/register", {"email": "new@example.com", "password": PASSWORD, "display_name": "New"}, 202,
     ["hash"]),
    ("/api/v1/users/me/password", {"current_password": PASSWORD, "new_password": NEW_PASSWORD}, 204,
     ["hash", "verify"]),
], ids=["login", "unknown-account", "register", "change-password"])
async def test_mvp_210_password_routes_do_not_block_the_event_loop(route, body, status, operations):
    passwords = _SlowPasswords(FAST_PASSWORDS)
    app, state = build_identity_app(password_service=passwords)
    user = await seed_user(state)
    token = state.jwt_service.generate_token_pair(
        user_id=user.user_id, email=user.email, role=user.role.value, session_id=uuid4())
    passwords.calls.clear()
    async with client_for(app) as c:
        response, ticks = await ticks_during(c.post(route, json=body, headers=bearer(token.access_token)))
    assert response.status_code == status, response.text
    assert ticks >= 8
    assert _off_loop(passwords) == operations


async def test_mvp_210_account_setup_hash_does_not_block_the_event_loop():
    passwords = _SlowPasswords(FAST_PASSWORDS)
    app, state = build_identity_app(password_service=passwords)
    app.include_router(users_router, prefix="/api/v1")
    user = await seed_user(state, email="clin-1@example.com", role=UserRole.CLINICIAN)
    link = await state.account_token_repository.issue(user.user_id, "account_setup", timedelta(hours=1))
    passwords.calls.clear()
    async with client_for(app) as c:
        response, ticks = await ticks_during(
            c.post("/api/v1/users/account-setup", json={"token": link, "new_password": NEW_PASSWORD}))
    assert response.status_code == 204, response.text
    assert ticks >= 8
    assert _off_loop(passwords) == ["hash"]


async def test_mvp_210_google_signup_hash_does_not_block_the_event_loop():
    passwords = _SlowPasswords(FAST_PASSWORDS)
    app, state = build_identity_app(password_service=passwords)
    enable_google_oauth(state, identity=GoogleIdentity(provider_user_id="g-new", email="new@example.com",
                                                       email_verified=True))
    async with client_for(app) as c:
        response, ticks = await ticks_during(google_sign_in(c))
    assert response.status_code == 200, response.text
    assert ticks >= 8
    assert _off_loop(passwords) == ["hash"]


class _CountingPasswords(PasswordService):
    def __init__(self, config):
        super().__init__(config)
        self._lock = threading.Lock()
        self.active = 0
        self.peak = 0

    def hash_password(self, password: str) -> str:
        with self._lock:
            self.active += 1
            self.peak = max(self.peak, self.active)
        time.sleep(0.05)
        with self._lock:
            self.active -= 1
        return "$argon2id$synthetic"


async def test_mvp_210_concurrent_hashes_are_bounded():
    svc = _CountingPasswords(PasswordConfig(argon2_time_cost=1, argon2_memory_cost=8192, max_concurrent_hashes=2))
    await asyncio.gather(*(svc.hash_password_async(PASSWORD) for _ in range(6)))
    assert svc.peak == 2


def test_mvp_210_the_bound_is_four_by_default_and_never_zero():
    assert PasswordConfig().max_concurrent_hashes == 4
    with pytest.raises(ValueError):
        PasswordConfig(max_concurrent_hashes=0)


class _HeldPasswords(PasswordService):
    """A hash does not return until the test releases it."""

    def __init__(self, config):
        super().__init__(config)
        self.release = threading.Event()

    def hash_password(self, password: str) -> str:
        self.release.wait(timeout=30)
        return "$argon2id$synthetic"


async def test_mvp_210_waiting_hashes_leave_the_default_executor_free():
    """The default executor also resolves host names (Postgres, HTTP): a login burst must not fill it."""
    default = ThreadPoolExecutor(max_workers=2)
    asyncio.get_running_loop().set_default_executor(default)
    svc = _HeldPasswords(PasswordConfig(argon2_time_cost=1, argon2_memory_cost=8192, max_concurrent_hashes=1))
    hashes = [asyncio.ensure_future(svc.hash_password_async(PASSWORD)) for _ in range(6)]
    try:
        await asyncio.sleep(0.05)
        assert await asyncio.wait_for(asyncio.to_thread(lambda: "free"), timeout=10) == "free"
    finally:
        svc.release.set()
        await asyncio.gather(*hashes)


_REQUEST_ID: contextvars.ContextVar[str] = contextvars.ContextVar("mvp_210_request_id", default="none")


class _ContextPasswords(PasswordService):
    def hash_password(self, password: str) -> str:
        return _REQUEST_ID.get()

    def verify_password(self, password: str, password_hash: str):
        return _REQUEST_ID.get()


async def test_mvp_210_the_worker_thread_keeps_the_request_context():
    """Log lines written while hashing keep the request id."""
    svc = _ContextPasswords(FAST_PASSWORDS)
    _REQUEST_ID.set("request-1")
    assert await svc.hash_password_async(PASSWORD) == "request-1"
    assert await svc.verify_password_async(PASSWORD, "$argon2id$synthetic") == "request-1"


# --- The password can change while a login's verify runs or waits for a thread (fix round 1) ---

LOGIN = "/api/v1/auth/login"
RIGHT = {"email": "alice@example.com", "password": PASSWORD}


class _HeldVerify(PasswordService):
    """The first ``held`` verifies do not start until the test releases them; later ones run at once."""

    def __init__(self, config, held: int = 1):
        super().__init__(config)
        self.started, self.release = threading.Semaphore(0), threading.Event()
        self._held, self._lock = held, threading.Lock()

    def verify_password(self, password: str, password_hash: str):
        with self._lock:
            hold, self._held = self._held > 0, self._held - 1
        if hold:
            self.started.release()
            assert self.release.wait(timeout=30)
        return super().verify_password(password, password_hash)


async def _change_password(client, state, user) -> None:
    token = state.jwt_service.generate_token_pair(
        user_id=user.user_id, email=user.email, role=user.role.value, session_id=uuid4())
    response = await client.post("/api/v1/users/me/password", headers=bearer(token.access_token),
                                 json={"current_password": PASSWORD, "new_password": NEW_PASSWORD})
    assert response.status_code == 204, response.text


async def _refused(response, state, user) -> None:
    assert response.status_code == 401 and "token" not in response.text
    assert response.json()["error"]["code"] == "INVALID_CREDENTIALS"
    assert await state.session_manager.get_user_sessions(user.user_id) == [] and "logins" not in state.stats


OLD_COST = PasswordConfig(argon2_time_cost=2, argon2_memory_cost=8192)


@pytest.mark.parametrize("stored", [FAST_PASSWORDS, OLD_COST], ids=["current-hash", "hash-to-migrate"])
async def test_mvp_210_a_login_that_overlaps_a_password_change_is_refused(stored):
    """The change ends every session, so a login that verified the old password must not start one after it."""
    seeded = build_identity_state(password_service=PasswordService(stored))
    user = await seed_user(seeded, login_attempts=2)
    passwords = _HeldVerify(FAST_PASSWORDS)
    app, state = build_identity_app(password_service=passwords, user_repository=seeded.user_repository,
                                    user_service=seeded.user_service)
    async with client_for(app) as c:
        overlapping = asyncio.create_task(c.post(LOGIN, json=RIGHT))
        try:
            assert await asyncio.to_thread(passwords.started.acquire, timeout=30)
            await _change_password(c, state, user)
            changed = await state.user_repository.get_by_id(user.user_id)
        finally:
            passwords.release.set()
            response = await overlapping
        await _refused(response, state, user)
        assert await state.user_repository.get_by_id(user.user_id) == changed  # no reset counter, no old password
        await login(c, password=NEW_PASSWORD)


@pytest.mark.parametrize("environment", ["staging", "production"])
async def test_mvp_210_the_verification_gate_does_not_confirm_a_password_changed_meanwhile(monkeypatch, environment):
    monkeypatch.setenv("ENVIRONMENT", environment)
    monkeypatch.setenv("CORS_ALLOWED_ORIGINS", "https://app.example")
    passwords = _HeldVerify(FAST_PASSWORDS)
    app, state = build_identity_app(password_service=passwords)
    user = await seed_user(state, verified=False)
    async with client_for(app) as c:
        overlapping = asyncio.create_task(c.post(LOGIN, json=RIGHT))
        try:
            assert await asyncio.to_thread(passwords.started.acquire, timeout=30)
            assert await state.user_repository.replace_password_hash(
                user.user_id, old_hash=user.password_hash, new_hash=passwords.hash_password(NEW_PASSWORD))
        finally:
            passwords.release.set()
            response = await overlapping
    await _refused(response, state, user)


async def _lock(client, state, user) -> None:
    for _ in range(5):
        await client.post(LOGIN, json=RIGHT | {"password": "Wrong-Horse-1"})


async def _suspend(client, state, user) -> None:
    state.user_repository._users[user.user_id].status = AccountStatus.SUSPENDED


async def _delete(client, state, user) -> None:
    assert (await state.user_service.delete_user(user_id=user.user_id, reason="synthetic")).success


async def _store_down(client, state, user) -> None:
    async def broken(user_id):
        raise RuntimeError("synthetic-secret")

    state.user_repository.get_by_id = broken


@pytest.mark.parametrize("change", [_change_password, _lock, _suspend, _delete, _store_down],
                         ids=["password-changed", "locked", "suspended", "deleted", "store-down"])
async def test_mvp_210_a_change_just_before_the_session_is_created_ends_that_session(change):
    """The change has revoked every session by then, so the login itself must take the late one back."""
    app, state = build_identity_app()
    user = await seed_user(state)
    create = state.session_manager.create_session
    with capture_logs() as logs:
        async with client_for(app) as c:

            async def change_then_create(**kwargs):
                await change(c, state, user)
                await state.session_manager.revoke_all_user_sessions(user.user_id)
                return await create(**kwargs)

            state.session_manager.create_session = change_then_create
            response = await c.post(LOGIN, json=RIGHT)
    await _refused(response, state, user)
    assert "synthetic-secret" not in repr(logs)


async def test_mvp_210_a_session_that_cannot_be_taken_back_still_gives_no_tokens():
    app, state = build_identity_app()
    user = await seed_user(state)
    create = state.session_manager.create_session

    async def suspend_then_create(**kwargs):
        await _suspend(None, state, user)
        return await create(**kwargs)

    async def broken(session_id):
        raise RuntimeError("synthetic-secret")

    state.session_manager.create_session, state.session_manager.revoke_session = suspend_then_create, broken
    with capture_logs() as logs:
        async with client_for(app) as c:
            response = await c.post(LOGIN, json=RIGHT)
    assert response.status_code == 401 and response.json()["error"]["code"] == "INVALID_CREDENTIALS"
    assert [e["error_type"] for e in logs if e["event"] == "login_session_revoke_failed"] == ["RuntimeError"]
    assert "synthetic-secret" not in repr(logs)


async def test_mvp_210_parallel_logins_that_migrate_one_hash_all_succeed():
    """Only one of them stores its new hash; the others must not be taken for logins with a changed password."""
    seeded = build_identity_state(password_service=PasswordService(OLD_COST))
    user = await seed_user(seeded)
    passwords = _HeldVerify(FAST_PASSWORDS, held=3)
    app, state = build_identity_app(password_service=passwords, user_repository=seeded.user_repository,
                                    user_service=seeded.user_service)
    async with client_for(app) as c:
        logins = [asyncio.create_task(c.post(LOGIN, json=RIGHT)) for _ in range(3)]
        try:
            for _ in logins:
                assert await asyncio.to_thread(passwords.started.acquire, timeout=30)
        finally:
            passwords.release.set()
            answers = await asyncio.gather(*logins)
    assert [r.status_code for r in answers] == [200] * 3
    assert len(await state.session_manager.get_user_sessions(user.user_id)) == 3
    stored = (await state.user_repository.get_by_id(user.user_id)).password_hash
    assert not passwords.needs_rehash(stored) and passwords.verify_password(PASSWORD, stored).is_valid
