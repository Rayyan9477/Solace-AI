"""WS-14.F1: the account-setup link and the password it sets succeed or fail together (in-memory store).

``tests/realinfra/accounts-roster-consent-erasure/test_ws14_f1_account_setup_atomic_pg.py`` holds the same checks on
Postgres.
"""
from __future__ import annotations

import asyncio
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace

import pytest
import structlog
from fixtures import (
    InMemoryAccountTokenRepository,
    InMemoryUserPreferencesRepository,
    InMemoryUserRepository,
)

from src.domain.entities import User
from src.domain.service import UserService
from src.domain.value_objects import AccountStatus, UserRole

OLD, NEW = "argon2-synthetic-old", "argon2-synthetic-new"


@pytest.fixture
async def env() -> SimpleNamespace:
    clock = SimpleNamespace(now=datetime.now(UTC))
    users, tokens = InMemoryUserRepository(), InMemoryAccountTokenRepository(now=lambda: clock.now)
    svc = UserService(user_repository=users, preferences_repository=InMemoryUserPreferencesRepository(),
                      account_token_repository=tokens)
    user = await users.save(User(email="clin-1@test.invalid", password_hash=OLD, display_name="Dr One",
                                 role=UserRole.CLINICIAN, status=AccountStatus.ACTIVE, email_verified=True))
    link = await tokens.issue(user.user_id, "account_setup", timedelta(hours=72))
    return SimpleNamespace(clock=clock, users=users, tokens=tokens, svc=svc, uid=user.user_id, link=link)


async def _stored(env: SimpleNamespace) -> User:
    return env.users._users[env.uid]


def _break(patch: pytest.MonkeyPatch, users: InMemoryUserRepository, step: str) -> None:
    async def broken(*args, **kwargs):
        raise RuntimeError(f"store down: {args} {kwargs}")  # quotes its input, as a database error can

    patch.setattr(users, step, broken)


@pytest.mark.parametrize("step", ["get_by_id", "set_password_hash"], ids=["read", "write"])
async def test_ws14_f1_a_failed_store_leaves_the_link_usable(env, monkeypatch, step) -> None:
    with monkeypatch.context() as patch, structlog.testing.capture_logs() as logs:
        _break(patch, env.users, step)
        failed = await env.svc.complete_account_setup(env.link, NEW)
    assert failed.error_code == "CHANGE_FAILED"
    assert (await _stored(env)).password_hash == OLD
    assert "account_setup_failed" in [entry["event"] for entry in logs]
    for secret in (env.link, NEW):
        assert secret not in repr(failed) and secret not in repr(logs)

    assert (await env.svc.complete_account_setup(env.link, NEW)).success
    assert (await _stored(env)).password_hash == NEW
    assert (await env.svc.complete_account_setup(env.link, "other")).error_code == "INVALID_TOKEN"
    assert (await _stored(env)).password_hash == NEW


async def test_ws14_f1_of_parallel_submissions_one_wins_and_the_password_is_its_own(env) -> None:
    results = await asyncio.gather(*(env.svc.complete_account_setup(env.link, f"{NEW}-{i}") for i in range(5)))
    winners = [i for i, result in enumerate(results) if result.success]
    assert len(winners) == 1
    assert [r.error_code for r in results if not r.success] == ["INVALID_TOKEN"] * 4
    assert (await _stored(env)).password_hash == f"{NEW}-{winners[0]}"


def _change_during_the_read(patch: pytest.MonkeyPatch, env: SimpleNamespace, **changes) -> None:
    read = env.users.get_by_id

    async def read_then_change(user_id):
        snapshot = (await read(user_id)).model_copy()  # a database read is a copy
        for name, value in changes.items():
            setattr(env.users._users[user_id], name, value)
        return snapshot

    patch.setattr(env.users, "get_by_id", read_then_change)


async def test_ws14_f1_an_on_call_change_made_during_the_setup_is_kept(env, monkeypatch) -> None:
    before = (await _stored(env)).updated_at
    _change_during_the_read(monkeypatch, env, is_on_call=True, phone_number="+15555550123")
    assert (await env.svc.complete_account_setup(env.link, NEW)).success
    user = await _stored(env)
    assert (user.password_hash, user.is_on_call, user.phone_number) == (NEW, True, "+15555550123")
    assert user.updated_at > before


@pytest.mark.parametrize("change", [
    {"status": AccountStatus.SUSPENDED}, {"role": UserRole.USER}, {"deleted_at": datetime.now(UTC)},
], ids=["suspended", "patient", "deleted"])
async def test_ws14_f1_an_account_taken_away_during_the_setup_gets_no_password(env, monkeypatch, change) -> None:
    _change_during_the_read(monkeypatch, env, **change)
    assert (await env.svc.complete_account_setup(env.link, NEW)).error_code == "INVALID_TOKEN"
    user = await _stored(env)
    assert user.password_hash == OLD
    assert {name: getattr(user, name) for name in change} == change


@pytest.mark.parametrize("change", [
    {"role": UserRole.USER}, {"status": AccountStatus.SUSPENDED}, {"deleted_at": datetime.now(UTC)},
], ids=["patient", "suspended", "deleted"])
async def test_ws14_f1_a_refused_account_gets_no_password_and_keeps_its_link(env, change) -> None:
    user = await _stored(env)
    allowed = {name: getattr(user, name) for name in change}
    for name, value in change.items():
        setattr(user, name, value)
    with structlog.testing.capture_logs() as logs:
        refused = await env.svc.complete_account_setup(env.link, NEW)
    assert (refused.success, refused.error_code) == (False, "INVALID_TOKEN")
    assert (await _stored(env)).password_hash == OLD
    assert {"account_setup_refused"} == {entry["event"] for entry in logs}
    assert env.link not in repr(logs) and NEW not in repr(logs)

    for name, value in allowed.items():
        setattr(user, name, value)
    assert (await env.svc.complete_account_setup(env.link, NEW)).success


@pytest.mark.parametrize("case", ["unknown", "expired", "other-purpose"])
async def test_ws14_f1_a_token_that_is_not_a_live_setup_link_sets_no_password(env, case) -> None:
    token = env.link
    if case == "unknown":
        token = "not-a-token"
    elif case == "expired":
        env.clock.now += timedelta(hours=72)
    else:
        token = await env.tokens.issue(env.uid, "email_verification", timedelta(hours=1))
    assert (await env.svc.complete_account_setup(token, NEW)).error_code == "INVALID_TOKEN"
    assert (await _stored(env)).password_hash == OLD
    if case == "other-purpose":
        assert await env.tokens.consume(token, "email_verification") == env.uid  # and it was not used up
