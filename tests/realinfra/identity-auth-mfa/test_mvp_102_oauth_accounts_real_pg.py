"""tests/realinfra/identity-auth-mfa/test_mvp_102_oauth_accounts_real_pg.py
MVP-102 on the migrated schema as solace_app: link rows round-trip, a subject cannot move users, no email is stored."""
from __future__ import annotations

import asyncio
from collections import Counter
from urllib.parse import parse_qs, urlsplit
from uuid import UUID, uuid4

import asyncpg
import pytest
import pytest_asyncio
from identity_testkit import (
    PASSWORD,
    EntityNotFoundError,
    GoogleIdentity,
    LinksErasedWithAccount,
    OAuthSubjectAlreadyLinked,
    PostgresAccountTokenRepository,
    PostgresErasureRequestRepository,
    PostgresOAuthAccountRepository,
    PostgresUserPreferencesRepository,
    PostgresUserRepository,
    bearer,
    build_identity_app,
    claims,
    client_for,
    enable_google_oauth,
    google_round_trip,
    google_sign_in,
)

pytestmark = [pytest.mark.realinfra, pytest.mark.integration]


async def test_mvp_102_postgres_oauth_link_round_trip(pg_migrated, insert_minimal_user):
    su = await asyncpg.connect(pg_migrated.dsn_superuser)
    try:
        owner, other = await insert_minimal_user(su), await insert_minimal_user(su)
        repo = PostgresOAuthAccountRepository()
        assert await repo.get_user_id("google", "g-rt-1") is None
        await repo.link(owner, "google", "g-rt-1")
        await repo.link(owner, "google", "g-rt-1")
        assert await repo.get_user_id("google", "g-rt-1") == owner
        with pytest.raises(OAuthSubjectAlreadyLinked):
            await repo.link(other, "google", "g-rt-1")
        assert await su.fetchval("SELECT email FROM oauth_accounts WHERE provider_user_id = 'g-rt-1'") is None
        assert await repo.delete_for_user(owner) == 1
        assert await repo.get_user_id("google", "g-rt-1") is None
    finally:
        await su.close()


@pytest_asyncio.fixture(loop_scope="session")
async def su(pg_migrated):
    conn = await asyncpg.connect(pg_migrated.dsn_superuser)
    try:
        yield conn
    finally:
        await conn.close()


async def _links(su, user_id) -> int:
    return await su.fetchval("SELECT count(*) FROM oauth_accounts WHERE user_id = $1", user_id)


async def _is_waiting(task: asyncio.Task) -> bool:
    done, _ = await asyncio.wait({task}, timeout=1.0)
    return not done


async def _finalize(user_id, publish=None) -> bool:
    async def _nothing(conn) -> None:
        return None

    return await PostgresErasureRequestRepository().finalize(
        user_id, request_id=uuid4(), reason="user_request", local_stores={}, expected_services=("memory-service",),
        publish=publish or _nothing, user_repository=PostgresUserRepository())


async def test_mvp_102_the_repository_runs_as_the_unprivileged_role(pg_migrated):
    role = await pg_migrated.app_pool.fetchrow(
        "SELECT rolname, rolsuper, rolbypassrls FROM pg_roles WHERE rolname = current_user")
    assert tuple(role) == ("solace_app", False, False)


async def test_mvp_102_of_two_accounts_at_once_one_gets_the_subject(su, insert_minimal_user):
    users = [await insert_minimal_user(su) for _ in range(5)]
    repo, subject = PostgresOAuthAccountRepository(), f"g-{uuid4()}"
    results = await asyncio.gather(*(repo.link(u, "google", subject) for u in users), return_exceptions=True)
    assert Counter(type(r).__name__ for r in results) == {"NoneType": 1, "OAuthSubjectAlreadyLinked": 4}
    assert await repo.get_user_id("google", subject) == users[results.index(None)]
    assert not any(subject in str(r) for r in results)


async def test_mvp_102_an_unknown_or_erased_account_cannot_be_linked(su, insert_minimal_user):
    user, repo = await insert_minimal_user(su), PostgresOAuthAccountRepository()
    assert await _finalize(user)
    for user_id in (user, uuid4()):
        with pytest.raises(EntityNotFoundError):
            await repo.link(user_id, "google", f"g-{uuid4()}")
    assert await _links(su, user) == 0


async def test_mvp_102_the_link_needs_the_password_that_was_verified(su, insert_minimal_user):
    user, repo = await insert_minimal_user(su), PostgresOAuthAccountRepository()
    current = await su.fetchval("SELECT password_hash FROM users WHERE id = $1", user)
    with pytest.raises(EntityNotFoundError):
        await repo.link(user, "google", f"g-{uuid4()}", password_hash="synthetic-old")
    assert await _links(su, user) == 0
    await repo.link(user, "google", f"g-{uuid4()}", password_hash=current)
    assert await _links(su, user) == 1


async def test_mvp_102_a_password_change_in_flight_wins_over_the_link(su, insert_minimal_user):
    user = await insert_minimal_user(su)
    current = await su.fetchval("SELECT password_hash FROM users WHERE id = $1", user)
    async with su.transaction():
        await su.execute("UPDATE users SET password_hash = 'synthetic-new' WHERE id = $1", user)
        link = asyncio.create_task(
            PostgresOAuthAccountRepository().link(user, "google", f"g-{uuid4()}", password_hash=current))
        assert await _is_waiting(link)
    with pytest.raises(EntityNotFoundError):
        await asyncio.wait_for(link, 10)
    assert await _links(su, user) == 0


# --- The erasure (hand-off of WS-14.16) ---


async def test_mvp_102_a_link_stored_after_the_store_erase_is_erased_and_counted(su, insert_minimal_user):
    user = await insert_minimal_user(su)
    await PostgresOAuthAccountRepository().link(user, "google", f"g-{uuid4()}")
    assert await _finalize(user) and await _links(su, user) == 0
    stores = await su.fetchval("SELECT local_stores ->> 'oauth_accounts' FROM erasure_requests WHERE user_id = $1", user)
    assert stores == "1"


async def test_mvp_102_the_erasure_waits_for_a_link_in_flight_and_erases_it(su, insert_minimal_user):
    user = await insert_minimal_user(su)
    async with su.transaction():
        await su.execute("SELECT 1 FROM users WHERE id = $1 FOR SHARE", user)
        await su.execute("INSERT INTO oauth_accounts (id, user_id, provider, provider_user_id) VALUES ($1, $2, 'google', $3)",
                         uuid4(), user, f"g-{uuid4()}")
        erasure = asyncio.create_task(_finalize(user))
        assert await _is_waiting(erasure)
    assert await asyncio.wait_for(erasure, 10) and await _links(su, user) == 0


async def test_mvp_102_a_link_during_the_erasure_waits_and_then_writes_nothing(su, insert_minimal_user):
    user, late = await insert_minimal_user(su), []

    async def _publish(conn) -> None:  # the users row is anonymised here, and not committed
        late.append(asyncio.create_task(PostgresOAuthAccountRepository().link(user, "google", f"g-{uuid4()}")))
        assert await _is_waiting(late[0])

    assert await _finalize(user, _publish)
    with pytest.raises(EntityNotFoundError):
        await asyncio.wait_for(late[0], 10)
    assert await _links(su, user) == 0


# --- The sign-in on Postgres ---


class _Plane:
    """The event plane; ``down`` fails the last step of an erasure."""

    down = False

    async def publish(self, event, *, conn=None) -> None:
        if self.down:
            raise ConnectionError("synthetic")


def _pg_app(**service):
    """The identity app whose accounts live in Postgres; nobody is authenticated when they are written."""
    app, state = build_identity_app()
    users, prefs, accounts = PostgresUserRepository(), PostgresUserPreferencesRepository(), PostgresOAuthAccountRepository()
    state.user_repository, state.oauth_account_repository = users, accounts
    state.user_service = type(state.user_service)(
        user_repository=users, preferences_repository=prefs, password_service=state.password_service,
        account_token_repository=PostgresAccountTokenRepository(),
        oauth_account_repository=LinksErasedWithAccount(),  # as in ``main``
        erasure_request_repository=PostgresErasureRequestRepository(), event_plane=_Plane(), **service)
    identity = GoogleIdentity(f"g-{uuid4()}", f"pat-{uuid4().hex[:12]}@example.com", True)
    enable_google_oauth(state, identity=identity)
    return app, state, identity


async def test_mvp_102_a_first_sign_in_a_second_one_and_the_deletion(pg_migrated, su):
    app, state, identity = _pg_app()
    async with client_for(app) as c:
        first, second = [claims((await google_sign_in(c)).json()["access_token"]) for _ in range(2)]
        assert first["sub"] == second["sub"]
        user = await state.user_repository.get_by_email(identity.email)
        assert str(user.user_id) == first["sub"]
        assert (user.status.value, user.email_verified, await _links(su, user.user_id)) == ("active", True, 1)
        assert (await state.user_service.delete_user(user.user_id)).success
        assert await _links(su, user.user_id) == 0
        assert claims((await google_sign_in(c)).json()["access_token"])["sub"] != first["sub"]


async def test_mvp_102_a_failed_deletion_keeps_the_only_way_in_until_a_repeated_one_ends_it(pg_migrated, su):
    down = {"store": True}

    async def erase_events(user_id) -> int:
        if down["store"]:
            raise ConnectionError("synthetic")
        return 0

    app, state, _identity = _pg_app(erase_events=erase_events)
    plane = state.user_service._event_plane
    async with client_for(app) as c:
        user_id = UUID(claims((await google_sign_in(c)).json()["access_token"])["sub"])
        for step in ("store", "last transaction"):
            down["store"], plane.down = step == "store", step != "store"
            assert not (await state.user_service.delete_user(user_id)).success
            assert claims((await google_sign_in(c)).json()["access_token"])["sub"] == str(user_id)
            assert await _links(su, user_id) == 1
        plane.down = False
        assert (await state.user_service.delete_user(user_id)).success
    assert await _links(su, user_id) == 0
    stores = await su.fetchval("SELECT local_stores ->> 'oauth_accounts' FROM erasure_requests WHERE user_id = $1", user_id)
    assert stores == "1"


async def test_mvp_102_a_failed_deletion_that_cannot_be_checked_either_keeps_the_link(pg_migrated, su, monkeypatch):
    """The erasure rolls back and the read after it fails too: the route must not delete the link on a guess."""
    app, state, _identity = _pg_app()
    async with client_for(app) as c:
        headers = bearer((await google_sign_in(c)).json()["access_token"])
        user_id = UUID(claims(headers["Authorization"].split()[1])["sub"])
        reauth = await c.post("/api/v1/auth/reauth", json={"purpose": "account_delete"}, headers=headers)
        with monkeypatch.context() as outage:
            async def users_go_down(*args, **kwargs):
                outage.setattr(state.user_repository, "get_by_id", down)
                await down()

            async def down(*args, **kwargs):
                raise ConnectionError("synthetic")

            outage.setattr(state.user_service._event_plane, "publish", users_go_down)
            r = await c.delete("/api/v1/users/me", headers={**headers, "X-Reauth-Token": reauth.json()["reauth_token"]})
        assert (r.status_code, r.json()["error"]["code"]) == (503, "ERASURE_INCOMPLETE")
        assert await su.fetchval("SELECT deleted_at IS NULL FROM users WHERE id = $1", user_id)
        assert await _links(su, user_id) == 1
        assert claims((await google_sign_in(c)).json()["access_token"])["sub"] == str(user_id)


async def test_mvp_102_a_sign_up_whose_commit_was_not_confirmed_is_finished(pg_migrated, su, monkeypatch):
    app, state, identity = _pg_app()
    save = state.user_repository.save_with_preferences

    async def lost(*args, **kwargs):
        await save(*args, **kwargs)
        raise ConnectionError("synthetic")

    async with client_for(app) as c:
        with monkeypatch.context() as outage:
            outage.setattr(state.user_repository, "save_with_preferences", lost)
            first = claims((await google_sign_in(c)).json()["access_token"])
        assert claims((await google_sign_in(c)).json()["access_token"])["sub"] == first["sub"]
    user = await state.user_repository.get_by_email(identity.email)
    assert (str(user.user_id), user.status.value, await _links(su, user.user_id)) == (first["sub"], "active", 1)


async def test_mvp_102_a_first_sign_in_that_cannot_link_leaves_no_row(pg_migrated, su, monkeypatch):
    async def down(*args, **kwargs):
        raise ConnectionError("synthetic")

    app, state, identity = _pg_app()
    monkeypatch.setattr(state.oauth_account_repository, "link", down)
    before = [await su.fetchval(f"SELECT count(*) FROM {table}") for table in ("users", "user_preferences")]  # noqa: S608
    async with client_for(app) as c:
        callback = await google_round_trip(c)
    assert parse_qs(urlsplit(callback.headers["location"]).query) == {"error": ["oauth_failed"]}
    assert await state.user_repository.get_by_email(identity.email) is None
    assert [await su.fetchval(f"SELECT count(*) FROM {table}") for table in ("users", "user_preferences")] == before  # noqa: S608


async def test_mvp_102_a_password_account_is_linked_by_its_password_only(pg_migrated, su):
    app, state, identity = _pg_app()
    created = await state.user_service.create_user(
        email=identity.email, password_hash=state.password_service.hash_password(PASSWORD), display_name="Pat",
        send_verification_email=False)
    uid = created.user.user_id
    row = await su.fetchrow("SELECT * FROM users WHERE id = $1", uid)
    async with client_for(app) as c:
        answers = []
        for password in ("Wrong-Horse-1", PASSWORD):
            query = parse_qs(urlsplit((await google_round_trip(c)).headers["location"]).query)
            assert query["error"] == ["account_link_required"]
            if not answers:
                assert await su.fetchrow("SELECT * FROM users WHERE id = $1", uid) == row  # the callback wrote nothing
            answers.append(await c.post("/api/v1/auth/oauth/google/link",
                                        json={"link_code": query["link_code"][0], "password": password}))
            assert await _links(su, uid) == len(answers) - 1
    assert [r.status_code for r in answers] == [401, 200]
    assert claims(answers[1].json()["access_token"])["sub"] == str(uid)
    after = await su.fetchrow("SELECT status, email_verified, login_attempts FROM users WHERE id = $1", uid)
    assert tuple(after) == ("active", True, 0)
