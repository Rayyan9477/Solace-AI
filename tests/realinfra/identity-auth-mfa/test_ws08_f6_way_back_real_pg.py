"""tests/realinfra/identity-auth-mfa/test_ws08_f6_way_back_real_pg.py
WS-08.F6 on the migrated schema as solace_app: a reset through the mailbox ends a second factor that is older than the first proof
of that mailbox, in the transaction that stores the new password. What counts as a proof is read from the rows alone."""
from __future__ import annotations

import asyncio
import hashlib
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace
from uuid import uuid4

import asyncpg
import pytest
import pytest_asyncio
from identity_testkit import (
    PASSWORD,
    PostgresMFARepository,
    PostgresOAuthAccountRepository,
    PostgresPasswordResetTokenStore,
    PostgresUserPreferencesRepository,
    PostgresUserRepository,
    UserRole,
    bearer,
    build_identity_app,
    client_for,
    login,
    seed_totp,
    seed_user,
)
from test_mvp_344_lost_factor_real_pg import _is_waiting, codec, su  # noqa: F401 - the fixtures

from solace_common.request_context import acting_as_user

pytestmark = [pytest.mark.realinfra, pytest.mark.integration]
RESET, CHANGE = "/api/v1/auth/password/reset", "/api/v1/users/me/password"
NEW, NEWER = "Brand-New-Horse-3", "Newer-Horse-4"
CODES = [f"code-{n}" for n in range(10)]
GONE = {"status": "password_reset", "second_factor_removed": True}
KEPT = {"status": "password_reset"}


@pytest_asyncio.fixture(loop_scope="session")
async def world(su):  # noqa: F811
    app, state = build_identity_app(
        user_repository=PostgresUserRepository(), preferences_repository=PostgresUserPreferencesRepository(),
        oauth_account_repository=PostgresOAuthAccountRepository(), mfa_repository=PostgresMFARepository(),
        reset_store=PostgresPasswordResetTokenStore())
    state.user_service._user_repo = state.user_repository
    async with client_for(app) as client:
        yield SimpleNamespace(state=state, client=client, su=su)


async def _somebody(world, role=UserRole.USER):
    return await seed_user(world.state, email=f"way-{uuid4().hex[:8]}@example.com", role=role)


async def _mailed(world, user) -> str:
    await world.state.password_reset.request_reset(user.email)
    return world.state.reset_mailer.sent[-1][1]


async def _reset(world, user, new: str = NEW) -> dict:
    r = await world.client.post(RESET, json={"token": await _mailed(world, user), "new_password": new})
    assert r.status_code == 200, r.text
    return r.json()


async def _factor(world, user) -> tuple[int, int]:
    """The factor of the user and its recovery codes, as rows."""
    return tuple(await world.su.fetchrow(
        "SELECT (SELECT count(*) FROM user_mfa_factors WHERE user_id = $1),"
        " (SELECT count(*) FROM mfa_recovery_codes WHERE user_id = $1)", user.user_id))


async def _password(world, user) -> str:
    return await world.su.fetchval("SELECT password_hash FROM users WHERE id = $1", user.user_id)


async def test_ws08_f6_the_reset_ends_a_factor_that_is_older_than_the_first_proof(world):
    user, other = await _somebody(world), await _somebody(world)
    for one in (user, other):
        await seed_totp(world.state, one, recovery_codes=CODES)
    assert await _reset(world, user) == GONE
    assert (await _factor(world, user), await _factor(world, other)) == ((0, 0), (1, 10))
    assert (await login(world.client, email=user.email, password=NEW))["access_token"]

    await seed_totp(world.state, user, recovery_codes=CODES)  # and now the owner sets one up
    assert await _reset(world, user, NEWER) == KEPT and await _factor(world, user) == (1, 10)


@pytest.mark.parametrize("role", [UserRole.CLINICIAN, UserRole.ADMIN])
async def test_ws08_f6_staff_keep_the_factor(world, role):
    user = await _somebody(world, role)
    await seed_totp(world.state, user, recovery_codes=CODES)
    assert await _reset(world, user) == KEPT and await _factor(world, user) == (1, 10)


async def test_ws08_f6_links_that_nobody_used_are_no_proof(world):
    """Mailed and replaced, ended by a password change, and expired."""
    user = await _somebody(world)
    for _ in range(2):
        await _mailed(world, user)
    assert await world.state.password_reset_store.revoke(user.user_id) == 1
    await world.state.password_reset_store.issue(user.user_id, uuid4().hex * 2, datetime.now(UTC) - timedelta(minutes=1))
    assert await world.state.password_reset_store.revoke(user.user_id) == 1
    await seed_totp(world.state, user)
    assert await _reset(world, user) == GONE


async def test_ws08_f6_links_that_a_reset_ended_do_not_count_as_used(world):
    """Two links are open only if they were stored at once; the one that was not used proves no more than the reset did."""
    user = await _somebody(world)
    await _reset(world, user)
    rows = await world.su.fetch(
        "SELECT used_at < expires_at AS used FROM password_reset_tokens WHERE user_id = $1", user.user_id)
    await _mailed(world, user)
    await _mailed(world, user)
    replaced = await world.su.fetchval(
        "SELECT count(*) FROM password_reset_tokens WHERE user_id = $1 AND used_at >= expires_at", user.user_id)
    assert [row["used"] for row in rows] == [True] and replaced == 1


@pytest.mark.parametrize(("linked_first", "answer"), [(True, KEPT), (False, GONE)])
async def test_ws08_f6_a_google_link_counts_from_the_time_it_was_made(world, linked_first, answer):
    user = await _somebody(world)

    async def link():
        await world.state.oauth_account_repository.link(user.user_id, "google", f"g-{uuid4()}")

    if linked_first:
        await link()
    await seed_totp(world.state, user)
    if not linked_first:
        await link()
    assert await _reset(world, user) == {**answer, "google_link_removed": True}


async def _change_password(world, user) -> None:
    """In the app. The login of this world does not see the factors in Postgres, so it asks for no code."""
    tokens = await login(world.client, email=user.email)
    r = await world.client.post(CHANGE, headers=bearer(tokens["access_token"]), json={
        "current_password": PASSWORD, "new_password": "Changed-Horse-5"})
    assert (r.status_code, r.json()["google_link_removed"]) == (200, True)


async def _proofs(world, user) -> list:
    """When somebody had proved the mailbox, as the rows say."""
    return [row["used_at"] for row in await world.su.fetch(
        "SELECT used_at FROM password_reset_tokens WHERE user_id = $1 AND used_at < expires_at ORDER BY used_at", user.user_id)]


@pytest.mark.parametrize("way", ["reset", "change"])
@pytest.mark.parametrize(("linked_first", "answer"), [(True, KEPT), (False, GONE)])
async def test_ws08_f6_what_a_google_link_proved_outlives_the_link(world, way, linked_first, answer):
    user = await _somebody(world)

    async def link():
        await world.state.oauth_account_repository.link(user.user_id, "google", f"g-{uuid4()}")

    if linked_first:
        await link()
        await link()  # the older of two counts
    await seed_totp(world.state, user, recovery_codes=CODES)
    if not linked_first:
        await link()
    linked_at = await world.su.fetchval("SELECT min(created_at) FROM oauth_accounts WHERE user_id = $1", user.user_id)
    if way == "change":
        await _change_password(world, user)
    else:
        assert await _reset(world, user) == {**answer, "google_link_removed": True}
        if not linked_first:
            return  # that reset took it off already
    proofs = await _proofs(world, user)
    assert await _reset(world, user, NEWER) == answer
    assert await _factor(world, user) == ((1, 10) if linked_first else (0, 0)) and proofs[0] == linked_at


async def test_ws08_f6_what_a_link_proved_is_written_once_and_is_no_link_that_works(world):
    user = await _somebody(world)
    store = world.state.password_reset_store
    await world.state.oauth_account_repository.link(user.user_id, "google", f"g-{uuid4()}")
    await _mailed(world, user)
    assert [await store.revoke(user.user_id) for _ in range(3)] == [1, 0, 0]
    assert len(await _proofs(world, user)) == 1
    rows = await world.su.fetch("SELECT token_hash, used_at FROM password_reset_tokens WHERE user_id = $1", user.user_id)
    assert len(rows) == 2 and all(row["used_at"] is not None and len(row["token_hash"]) == 64 for row in rows)


async def test_ws08_f6_a_link_that_was_used_after_the_factor_is_no_proof(world):
    """Such as one that was used before this rule: that reset did not judge the factor."""
    user = await _somebody(world)
    await seed_totp(world.state, user)
    token = await _mailed(world, user)
    assert await world.state.password_reset_store.redeem(hashlib.sha256(token.encode()).hexdigest()) == user.user_id
    assert len(await _proofs(world, user)) == 1
    assert await _reset(world, user) == GONE


async def test_ws08_f6_over_the_budget_one_link_is_stored_and_only_while_none_works(world):
    user, store, half_an_hour = await _somebody(world), world.state.password_reset_store, timedelta(minutes=30)

    async def issue(ttl=half_an_hour):
        return await store.issue(user.user_id, uuid4().hex * 2, datetime.now(UTC) + ttl, only_if_none_works=True)

    assert sorted(await asyncio.gather(*(issue() for _ in range(5)))) == [False] * 4 + [True]
    assert await issue() is False
    await world.su.execute("UPDATE password_reset_tokens SET expires_at = now() WHERE user_id = $1", user.user_id)
    assert await issue() is True
    assert await store.issue(user.user_id, uuid4().hex * 2, datetime.now(UTC) + half_an_hour) is True


async def test_ws08_f6_over_the_budget_the_mail_goes_out_when_the_last_link_is_dead(world):
    user, service, mails = await _somebody(world), world.state.password_reset, world.state.reset_mailer.sent
    await _mailed(world, user)
    sent = len(mails)
    await service.request_reset(user.email, only_if_none_works=True)
    assert len(mails) == sent
    await world.su.execute("UPDATE password_reset_tokens SET expires_at = now() WHERE user_id = $1", user.user_id)
    await service.request_reset(user.email, only_if_none_works=True)
    assert len(mails) == sent + 1
    r = await world.client.post(RESET, json={"token": mails[-1][1], "new_password": NEW})
    assert r.status_code == 200


async def test_ws08_f6_a_refused_mail_leaves_no_link_and_the_next_request_brings_one(world, monkeypatch):
    user, other = await _somebody(world), await _somebody(world)
    service, mails = world.state.password_reset, world.state.reset_mailer.sent
    others = await _mailed(world, other)
    await _reset(world, user)  # its used token stays: it proves the mailbox
    refused: list[str] = []

    async def refuse(_user, token, *, expiry_minutes):
        refused.append(token)
        return False

    with monkeypatch.context() as patch:
        patch.setattr(world.state.reset_mailer, "send", refuse)
        for _ in range(2):
            await service.request_reset(user.email, only_if_none_works=True)
    rows = await world.su.fetch("SELECT used_at < expires_at AS used FROM password_reset_tokens WHERE user_id = $1", user.user_id)
    assert len(refused) == 2 and [row["used"] for row in rows] == [True]
    sent = len(mails)
    await service.request_reset(user.email, only_if_none_works=True)
    assert len(mails) == sent + 1
    for token, status in ((refused[-1], 400), (mails[-1][1], 200), (others, 200)):
        assert (await world.client.post(RESET, json={"token": token, "new_password": NEWER})).status_code == status


async def test_ws08_f6_a_link_that_was_used_is_not_withdrawn(world):
    user, store = await _somebody(world), world.state.password_reset_store
    used = hashlib.sha256((await _mailed(world, user)).encode()).hexdigest()
    assert await store.redeem(used) == user.user_id
    await store.withdraw(used)
    assert len(await _proofs(world, user)) == 1


class _FailsAfterwards(PostgresMFARepository):
    async def delete_for_user(self, user_id, *, conn=None) -> int:
        assert await super().delete_for_user(user_id, conn=conn) == 1
        raise asyncpg.InterfaceError("synthetic")


async def test_ws08_f6_a_failure_after_the_factor_went_brings_everything_back(world):
    user = await _somebody(world)
    await seed_totp(world.state, user, recovery_codes=CODES)
    before, token, service = await _password(world, user), await _mailed(world, user), world.state.password_reset
    service._factors, factors = _FailsAfterwards(), service._factors
    r = await world.client.post(RESET, json={"token": token, "new_password": NEW})
    assert r.status_code == 503 and "synthetic" not in r.text
    assert (await _password(world, user), await _factor(world, user)) == (before, (1, 10))
    service._factors = factors
    r = await world.client.post(RESET, json={"token": token, "new_password": NEW})
    assert (r.status_code, r.json()) == (200, GONE)


async def test_ws08_f6_the_user_of_the_request_does_not_matter(world):
    """Row level security shows the factor to its own user only: a look-up as somebody else would find none and say nothing."""
    user, other = await _somebody(world), await _somebody(world)
    await seed_totp(world.state, user)
    token = await _mailed(world, user)
    with acting_as_user(other.user_id):
        done = await world.state.password_reset.reset(token, NEW)
    assert done.factor_removed is True and await _factor(world, user) == (0, 0)


async def test_ws08_f6_an_enrollment_on_its_way_is_waited_for_and_goes_too(world):
    user = await _somebody(world)
    await seed_totp(world.state, user, confirmed=False)
    token, su = await _mailed(world, user), world.su  # noqa: F811
    async with su.transaction():
        await su.execute("SELECT 1 FROM users WHERE id = $1 FOR SHARE", user.user_id)
        reset = asyncio.create_task(world.client.post(RESET, json={"token": token, "new_password": NEW}))
        assert await _is_waiting(reset)
        await su.execute("UPDATE user_mfa_factors SET confirmed_at = clock_timestamp() WHERE user_id = $1", user.user_id)
    assert (await asyncio.wait_for(reset, 10)).json() == GONE and await _factor(world, user) == (0, 0)


async def test_ws08_f6_a_first_code_that_comes_during_the_reset_turns_nothing_on(world):
    user = await _somebody(world)
    await seed_totp(world.state, user, confirmed=False)
    secret = (await world.state.mfa_repository.get_factor(user.user_id)).secret_ciphertext
    token, su = await _mailed(world, user), world.su  # noqa: F811
    async with su.transaction():
        await su.execute("SELECT 1 FROM user_mfa_factors WHERE user_id = $1 FOR UPDATE", user.user_id)  # holds the deletion up
        reset = asyncio.create_task(world.client.post(RESET, json={"token": token, "new_password": NEW}))
        assert await _is_waiting(reset)
        confirm = asyncio.create_task(world.state.mfa_repository.confirm_factor(
            user.user_id, 1, CODES, secret_ciphertext=secret))
        assert await _is_waiting(confirm)
    assert (await asyncio.wait_for(reset, 10)).json() == KEPT
    assert await asyncio.wait_for(confirm, 10) is False and await _factor(world, user) == (0, 0)
    assert (await login(world.client, email=user.email, password=NEW))["access_token"]
