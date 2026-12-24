"""MVP-106: users and user_preferences are written in one transaction on Postgres."""
from __future__ import annotations

from uuid import uuid4

import pytest
from conftest import build_repo

from solace_common.request_context import acting_as_user

pytestmark = [pytest.mark.realinfra, pytest.mark.integration]


async def test_mvp_106_failed_preferences_insert_leaves_no_users_row(us, cpm_default, superuser_conn) -> None:
    repo, svc_mod = us.mod("infrastructure.postgres_repository"), us.mod("domain.service")
    svc = svc_mod.UserService(user_repository=build_repo(repo.PostgresUserRepository),
                              preferences_repository=build_repo(repo.PostgresUserPreferencesRepository),
                              integration_settings=svc_mod.ServiceIntegrationSettings(
                                  notification_service_url="http://127.0.0.1:9"))
    email = f"tx-{uuid4().hex[:8]}@test.invalid"
    before = await superuser_conn.fetchval("SELECT count(*) FROM users")
    await superuser_conn.execute("REVOKE INSERT ON user_preferences FROM solace_app")
    try:
        failed = await svc.create_user(email=email, password_hash="argon2-synthetic", display_name="Tx")
    finally:
        await superuser_conn.execute("GRANT INSERT ON user_preferences TO solace_app")
    assert failed.success is False and failed.error == "Registration failed"
    assert await superuser_conn.fetchval("SELECT count(*) FROM users") == before
    assert (await svc.create_user(email=email, password_hash="argon2-synthetic", display_name="Tx")).success is True


async def test_mvp_106_duplicate_email_is_refused_by_the_index_and_writes_nothing(us, cpm_default, superuser_conn) -> None:
    repo, ent, base = (us.mod("infrastructure.postgres_repository"), us.mod("domain.entities"),
                       us.mod("infrastructure.repository"))
    users, prefs = build_repo(repo.PostgresUserRepository), build_repo(repo.PostgresUserPreferencesRepository)
    email = f"dup-{uuid4().hex[:8]}@test.invalid"

    async def _signup():
        user = ent.User(email=email, password_hash="argon2-synthetic", display_name="Dup")
        with acting_as_user(user.user_id):
            await users.save_with_preferences(user, ent.UserPreferences(user_id=user.user_id),
                                              preferences_repository=prefs)

    await _signup()
    before = await superuser_conn.fetchrow(
        "SELECT (SELECT count(*) FROM users) AS users, (SELECT count(*) FROM user_preferences) AS prefs")
    with pytest.raises(base.DuplicateEntityError) as refused:
        await _signup()
    assert refused.value.__suppress_context__ is True  # asyncpg's text quotes the address
    assert await superuser_conn.fetchrow(
        "SELECT (SELECT count(*) FROM users) AS users, (SELECT count(*) FROM user_preferences) AS prefs") == before


async def test_mvp_327_update_preferences_keeps_stored_choices_without_a_request_context(
        us, cpm_default, superuser_conn, seed_user) -> None:
    """SPE-1: read as nobody, the row is hidden by RLS, and the default-create upsert then reset the user's
    privacy choices. Read as the owner, only the requested field changes."""
    repo, ent, svc_mod = (us.mod("infrastructure.postgres_repository"), us.mod("domain.entities"),
                          us.mod("domain.service"))
    owner = await seed_user(role="user", status="active", locale="en-US")
    prefs = build_repo(repo.PostgresUserPreferencesRepository)
    with acting_as_user(owner):
        await prefs.save(ent.UserPreferences(user_id=owner, data_sharing_improvement=False, notification_email=False))
    svc = svc_mod.UserService(user_repository=build_repo(repo.PostgresUserRepository), preferences_repository=prefs)
    result = await svc.update_preferences(owner, theme="dark")
    row = await superuser_conn.fetchrow(
        "SELECT theme, data_sharing_improvement, notification_email FROM user_preferences WHERE user_id = $1", owner)
    assert (result.success, result.error_code) == (True, None)
    assert tuple(row) == ("dark", False, False)
