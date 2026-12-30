"""tests/realinfra/identity-auth-mfa/test_ws08_f5_new_password_real_pg.py
WS-08.F5 on the migrated schema as solace_app: "Forgot password" and a password change remove the links to Google accounts in the
transaction that stores the new password, also when a link is made at the same time."""
from __future__ import annotations

import asyncio
import hashlib
from datetime import UTC, datetime, timedelta
from urllib.parse import parse_qs, urlsplit
from uuid import uuid4

import asyncpg
import pytest
import pytest_asyncio
from identity_testkit import (
    PASSWORD,
    EntityNotFoundError,
    GoogleIdentity,
    PostgresMFARepository,
    PostgresOAuthAccountRepository,
    PostgresPasswordResetTokenStore,
    PostgresUserPreferencesRepository,
    PostgresUserRepository,
    RepositoryError,
    bearer,
    build_identity_app,
    client_for,
    enable_google_oauth,
    google_round_trip,
    login,
    seed_user,
)
from test_mvp_344_lost_factor_real_pg import _is_waiting, codec, su  # noqa: F401 - the fixtures

pytestmark = [pytest.mark.realinfra, pytest.mark.integration]
V1 = "/api/v1"
OAUTH = f"{V1}/auth/oauth/google"
NEW, NEW_HASH = "Brand-New-Horse-3", "synthetic-new-hash"
BOTH_WAYS = pytest.mark.parametrize("way", ["reset", "change"])


async def _links(su, user_id) -> int:  # noqa: F811
    return await su.fetchval("SELECT count(*) FROM oauth_accounts WHERE user_id = $1", user_id)


async def _password(su, user_id) -> str:  # noqa: F811
    return await su.fetchval("SELECT password_hash FROM users WHERE id = $1", user_id)


async def _linked(su, insert_minimal_user, count: int = 1):  # noqa: F811
    user_id = await insert_minimal_user(su)
    await su.execute("UPDATE users SET status = 'active' WHERE id = $1", user_id)
    for _ in range(count):
        await PostgresOAuthAccountRepository().link(user_id, "google", f"g-{uuid4()}")
    return user_id


async def _issued(user_id) -> str:
    token_hash = hashlib.sha256(uuid4().bytes).hexdigest()
    await PostgresPasswordResetTokenStore().issue(user_id, token_hash, datetime.now(UTC) + timedelta(minutes=30))
    return token_hash


async def _sets(way: str, user_id, *, token_hash: str = "", old_hash: str = "", links=None) -> int | None:
    """Store ``NEW_HASH`` the one or the other way; how many links went, or None if it was refused."""
    links = links or PostgresOAuthAccountRepository()
    if way == "change":
        return await PostgresUserRepository().change_password(
            user_id, old_hash=old_hash, new_hash=NEW_HASH, oauth_account_repository=links)
    done = await PostgresPasswordResetTokenStore().complete_reset(
        token_hash, NEW_HASH, user_repository=PostgresUserRepository(), oauth_account_repository=links,
        mfa_repository=PostgresMFARepository())
    assert done is None or done[0] == user_id
    return None if done is None else done[1]


@BOTH_WAYS
async def test_ws08_f5_the_new_password_and_the_end_of_the_links_of_this_account_are_one(su, insert_minimal_user, way):  # noqa: F811
    user_id, other = await _linked(su, insert_minimal_user, 2), await _linked(su, insert_minimal_user)
    proof = {"token_hash": await _issued(user_id), "old_hash": await _password(su, user_id)}
    assert await _sets(way, user_id, **proof) == 2
    assert (await _password(su, user_id), await _links(su, user_id), await _links(su, other)) == (NEW_HASH, 0, 1)
    await PostgresOAuthAccountRepository().link(user_id, "google", f"g-{uuid4()}", password_hash=NEW_HASH)
    assert await _sets(way, user_id, **proof) is None and await _links(su, user_id) == 1  # the proof is worth nothing now
    without = await _linked(su, insert_minimal_user, 0)
    assert await _sets(way, without, token_hash=await _issued(without), old_hash=await _password(su, without)) == 0


@BOTH_WAYS
async def test_ws08_f5_links_that_the_database_keeps_keep_the_password_too(su, insert_minimal_user, way):  # noqa: F811
    user_id = await _linked(su, insert_minimal_user)
    before = await _password(su, user_id)
    proof = {"token_hash": await _issued(user_id), "old_hash": before}
    await su.execute("REVOKE DELETE ON oauth_accounts FROM solace_app")
    try:
        with pytest.raises(RepositoryError) as failed:
            await _sets(way, user_id, **proof)
    finally:
        await su.execute("GRANT DELETE ON oauth_accounts TO solace_app")
    assert failed.value.__cause__ is None and NEW_HASH not in str(failed.value)
    assert (await _password(su, user_id), await _links(su, user_id)) == (before, 1)
    assert await _sets(way, user_id, **proof) == 1  # the token of the mail was not used up


class _FailsAfterwards(PostgresOAuthAccountRepository):
    async def delete_for_user(self, user_id, *, conn=None) -> int:
        assert await super().delete_for_user(user_id, conn=conn) == 1
        raise asyncpg.InterfaceError("synthetic")


@BOTH_WAYS
async def test_ws08_f5_a_failure_after_the_links_went_brings_them_back(su, insert_minimal_user, way):  # noqa: F811
    user_id = await _linked(su, insert_minimal_user)
    before = await _password(su, user_id)
    with pytest.raises(RepositoryError):
        await _sets(way, user_id, token_hash=await _issued(user_id), old_hash=before, links=_FailsAfterwards())
    assert (await _password(su, user_id), await _links(su, user_id)) == (before, 1)


@BOTH_WAYS
async def test_ws08_f5_a_link_on_its_way_is_waited_for_and_goes_too(su, insert_minimal_user, way):  # noqa: F811
    user_id = await _linked(su, insert_minimal_user, 0)
    proof = {"token_hash": await _issued(user_id), "old_hash": await _password(su, user_id)}
    async with su.transaction():
        await su.execute("SELECT 1 FROM users WHERE id = $1 FOR SHARE", user_id)
        await su.execute("INSERT INTO oauth_accounts (id, user_id, provider, provider_user_id) VALUES ($1, $2, 'google', $3)",
                         uuid4(), user_id, f"g-{uuid4()}")
        change = asyncio.create_task(_sets(way, user_id, **proof))
        assert await _is_waiting(change)
    assert await asyncio.wait_for(change, 10) == 1 and await _links(su, user_id) == 0


@BOTH_WAYS
async def test_ws08_f5_a_link_that_the_old_password_proved_waits_for_the_change_and_is_refused(su, insert_minimal_user, way):  # noqa: F811
    user_id = await _linked(su, insert_minimal_user)
    before = await _password(su, user_id)
    proof = {"token_hash": await _issued(user_id), "old_hash": before}
    async with su.transaction():
        await su.execute("SELECT 1 FROM oauth_accounts WHERE user_id = $1 FOR UPDATE", user_id)  # holds the deletion up
        change = asyncio.create_task(_sets(way, user_id, **proof))
        assert await _is_waiting(change)
        link = asyncio.create_task(
            PostgresOAuthAccountRepository().link(user_id, "google", f"g-{uuid4()}", password_hash=before))
        assert await _is_waiting(link)
    assert await asyncio.wait_for(change, 10) == 1
    with pytest.raises(EntityNotFoundError):
        await asyncio.wait_for(link, 10)
    assert await _links(su, user_id) == 0


# --- The routes ---


@pytest_asyncio.fixture(loop_scope="session")
async def world(su):  # noqa: F811
    app, state = build_identity_app(
        user_repository=PostgresUserRepository(), preferences_repository=PostgresUserPreferencesRepository(),
        oauth_account_repository=PostgresOAuthAccountRepository(), reset_store=PostgresPasswordResetTokenStore())
    state.user_service._user_repo = state.user_repository
    async with client_for(app) as client:
        yield state, client


async def _somebody(state):
    user = await seed_user(state, email=f"new-{uuid4().hex[:8]}@example.com")
    subject = f"g-{uuid4()}"
    enable_google_oauth(state, identity=GoogleIdentity(subject, user.email, True))
    return user, subject


async def _callback(client) -> dict[str, str]:
    query = parse_qs(urlsplit((await google_round_trip(client)).headers["location"]).query)
    return {name: value for name, [value] in query.items()}


async def _prepare(state, client, way: str, user):
    """The request that sets the new password, ready to send."""
    if way == "change":
        tokens = await login(client, email=user.email)
        return lambda: client.post(f"{V1}/users/me/password", headers=bearer(tokens["access_token"]), json={
            "current_password": PASSWORD, "new_password": NEW})
    await state.password_reset.request_reset(user.email)
    token = state.reset_mailer.sent[-1][1]
    return lambda: client.post(f"{V1}/auth/password/reset", json={"token": token, "new_password": NEW})


@BOTH_WAYS
async def test_ws08_f5_the_google_account_of_somebody_else_opens_nothing_after_the_new_password(su, world, way):  # noqa: F811
    state, client = world
    user, subject = await _somebody(state)
    link_code = (await _callback(client))["link_code"]
    r = await client.post(f"{OAUTH}/link", json={"link_code": (await _callback(client))["link_code"], "password": PASSWORD})
    assert r.status_code == 200 and await _links(su, user.user_id) == 1
    code, send = (await _callback(client))["code"], await _prepare(state, client, way, user)
    r = await send()
    assert r.status_code == 200 and r.json()["google_link_removed"] is True and subject not in r.text
    assert await _links(su, user.user_id) == 0
    r = await client.post(f"{OAUTH}/exchange", json={"code": code})
    assert (r.status_code, r.json()["error"]["code"]) == (401, "ACCOUNT_UNAVAILABLE")
    r = await client.post(f"{OAUTH}/link", json={"link_code": link_code, "password": NEW})
    assert (r.status_code, r.json()["error"]["code"]) == (400, "INVALID_CODE")
    answer = await _callback(client)
    assert answer["error"] == "account_link_required" and await _links(su, user.user_id) == 0
    r = await client.post(f"{OAUTH}/link", json={"link_code": answer["link_code"], "password": NEW})
    assert r.status_code == 200 and await _links(su, user.user_id) == 1


@BOTH_WAYS
async def test_ws08_f5_of_a_link_and_a_change_at_the_same_time_no_link_is_left(su, world, way):  # noqa: F811
    """Whichever wins: a link made with the old password goes with it, or is refused, and nobody stays signed in."""
    state, client = world
    seen = set()
    for pause in (0, 0.005, 0.01, 0.02, 0.03, 0.05, 0.08, 0.12):
        user, _subject = await _somebody(state)
        link_code, send = (await _callback(client))["link_code"], await _prepare(state, client, way, user)

        async def changes(send=send, pause=pause):
            await asyncio.sleep(pause)
            return await send()

        linked, changed = await asyncio.gather(
            client.post(f"{OAUTH}/link", json={"link_code": link_code, "password": PASSWORD}), changes())
        assert changed.is_success, changed.text
        assert await _links(su, user.user_id) == 0
        if linked.status_code == 200:
            r = await client.post(f"{V1}/auth/refresh", json={"refresh_token": linked.json()["refresh_token"]})
            assert r.status_code == 401
        seen.add(linked.status_code)
        assert seen <= {200, 400, 401}
        await login(client, email=user.email, password=NEW)
