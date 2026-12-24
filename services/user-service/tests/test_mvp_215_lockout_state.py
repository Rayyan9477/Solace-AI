"""MVP-215 / MVP-219: lockout resets when it expires, never extends while active, and wins over verification state.

``tests/realinfra/accounts-roster-consent-erasure/test_mvp_215_lockout_pg.py`` holds the store checks on Postgres,
where the lock is decided in production.
"""
from __future__ import annotations

from datetime import UTC, datetime, timedelta
from urllib.parse import parse_qs, urlparse

import pytest
from fastapi.testclient import TestClient
from fixtures import InMemoryUserPreferencesRepository, InMemoryUserRepository
from test_oauth_endpoints import HTTPS, START, _build_oauth_app, _stub_verifier_for

from src.domain.entities import User
from src.domain.service import UserService
from src.domain.value_objects import AccountStatus
from src.oauth import InMemoryOAuthStateStore


def _user(**fields) -> User:
    base = {"email": "alice@example.com", "password_hash": "$argon2id$synthetic", "display_name": "Alice",
            "status": AccountStatus.ACTIVE, "email_verified": True}
    return User(**(base | fields))


def _fail(user: User, times: int = 1) -> None:
    for _ in range(times):
        user.record_login_attempt(success=False, max_attempts=5, lockout_duration_minutes=30)


def _past() -> datetime:
    return datetime.now(UTC) - timedelta(seconds=1)


def _future() -> datetime:
    return datetime.now(UTC) + timedelta(minutes=10)


# --- The entity ---


def test_mvp_215_expired_lock_resets_the_failure_counter():
    user = _user()
    _fail(user, 5)
    assert user.is_locked() and user.login_attempts == 5
    user.locked_until = _past()
    assert user.lock_expired() is True
    _fail(user, 1)
    assert (user.login_attempts, user.is_locked(), user.locked_until) == (1, False, None)


def test_mvp_215_only_a_lock_in_the_past_has_expired():
    assert _user().lock_expired() is False
    assert _user(locked_until=_future()).lock_expired() is False
    assert _user(locked_until=_past()).lock_expired() is True


def test_mvp_215_five_new_failures_after_expiry_lock_again():
    user = _user()
    _fail(user, 5)
    user.locked_until = _past()
    _fail(user, 4)
    assert not user.is_locked() and user.login_attempts == 4
    _fail(user, 1)
    assert user.is_locked() and user.login_attempts == 5


def test_mvp_215_failures_during_an_active_lock_do_not_extend_it():
    user = _user()
    _fail(user, 5)
    first_lock = user.locked_until
    _fail(user, 3)
    assert (user.locked_until, user.login_attempts) == (first_lock, 5)


def test_mvp_215_success_still_clears_everything():
    user = _user(login_attempts=3)
    user.record_login_attempt(success=True, max_attempts=5, lockout_duration_minutes=30)
    assert (user.login_attempts, user.locked_until) == (0, None) and user.last_login is not None


@pytest.mark.parametrize("status", [AccountStatus.PENDING_VERIFICATION, AccountStatus.ACTIVE])
def test_mvp_219_lock_is_reported_before_verification_state(status):
    user = _user(status=status, email_verified=status is AccountStatus.ACTIVE, login_attempts=5,
                 locked_until=_future())
    allowed, reason = user.can_login()
    assert allowed is False
    assert reason.startswith("Account is locked")


def test_mvp_219_expired_lock_on_pending_account_reports_verification():
    user = _user(status=AccountStatus.PENDING_VERIFICATION, email_verified=False, login_attempts=5, locked_until=_past())
    assert user.can_login() == (False, "Email verification required")


def test_mvp_219_deletion_and_suspension_are_reported_before_the_lock():
    user = _user(status=AccountStatus.SUSPENDED, locked_until=_future())
    assert user.can_login() == (False, "Account is suspended")
    user.deleted_at = _past()
    assert user.can_login() == (False, "Account has been deleted")


# --- The in-memory store keeps the rules of the Postgres store ---


@pytest.fixture
def users() -> InMemoryUserRepository:
    return InMemoryUserRepository()


@pytest.fixture
def svc(users) -> UserService:
    return UserService(user_repository=users, preferences_repository=InMemoryUserPreferencesRepository())


async def _attempts(svc: UserService, user: User, times: int) -> None:
    for _ in range(times):
        await svc.record_login_attempt(user.user_id, success=False)


async def test_mvp_215_store_one_wrong_password_after_expiry_does_not_lock_again(users, svc):
    user = await users.save(_user(login_attempts=5, locked_until=_past()))
    await _attempts(svc, user, 1)
    stored = await users.get_by_id(user.user_id)
    assert (stored.login_attempts, stored.locked_until) == (1, None)
    assert await svc.record_login_attempt(user.user_id, success=True) is True


async def test_mvp_215_store_five_new_failures_after_expiry_lock_again(users, svc):
    user = await users.save(_user(login_attempts=5, locked_until=_past()))
    await _attempts(svc, user, 4)
    assert not (await users.get_by_id(user.user_id)).is_locked()
    await _attempts(svc, user, 1)
    stored = await users.get_by_id(user.user_id)
    assert stored.is_locked() and stored.login_attempts == 5


async def test_mvp_215_store_failures_during_an_active_lock_do_not_extend_it(users, svc):
    until = _future()
    user = await users.save(_user(login_attempts=5, locked_until=until))
    await _attempts(svc, user, 3)
    stored = await users.get_by_id(user.user_id)
    assert (stored.login_attempts, stored.locked_until) == (5, until)


# --- The Google callback lets "Email verification required" pass, so the lock must win over it ---


async def test_mvp_219_google_callback_refuses_a_locked_pending_account():
    email = "locked-pending@example.com"
    app = _build_oauth_app(store=InMemoryOAuthStateStore(), verifier=_stub_verifier_for(email))
    with TestClient(app, base_url=HTTPS) as client:
        # Verified but not yet active, so the callback does not activate the account.
        user = await app.state.service.user_repository.save(_user(
            email=email, status=AccountStatus.PENDING_VERIFICATION, login_attempts=5, locked_until=_future()))
        await app.state.service.oauth_account_repository.link(user.user_id, "google", "google-sub-123")
        start = client.get(START, follow_redirects=False)
        state = parse_qs(urlparse(start.headers["location"]).query)["state"][0]
        response = client.get("/api/v1/auth/oauth/google/callback", params={"code": "c-1", "state": state},
                              follow_redirects=False)
    assert response.status_code == 302, response.text
    assert response.headers["location"] == "https://app.example/auth/done?error=account_unavailable"
