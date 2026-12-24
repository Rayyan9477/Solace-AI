"""MVP-218: user PII is ciphertext at rest, found by blind index, bound to its row and readable after key rotation."""
from __future__ import annotations

import asyncio
import json
from uuid import UUID, uuid4

import pytest
import structlog

from solace_common.request_context import acting_as_user
from solace_security.phi_codec import PHIDecryptError, get_phi_codec, reset_phi_codec

pytestmark = [pytest.mark.realinfra, pytest.mark.integration]
PII = ("email", "display_name", "phone_number", "bio")
STORED = "SELECT email, email_hash, display_name, phone_number, bio, encryption_key_id FROM users WHERE id = $1"


def _user(us, email, **fields):
    return us.mod("domain.entities").User(**{
        "email": email, "password_hash": "argon2-synthetic", "display_name": "Alice Example",
        "phone_number": "+15555550111", "bio": "free text about me", **fields})


def _users(us):
    return us.mod("infrastructure.postgres_repository").PostgresUserRepository()


def _plain(user_id: UUID, row) -> dict:
    codec = get_phi_codec()
    return {name: codec.decrypt(row[name], field=f"users.{name}", owner_id=user_id) for name in PII}


def _rotate(monkeypatch, *, retired: dict[str, str]) -> None:
    """Make ``test-k2`` the active key, as an operator does."""
    monkeypatch.setenv("ENCRYPTION_MASTER_KEY", "cd" * 32)
    monkeypatch.setenv("ENCRYPTION_KEY_ID", "test-k2")
    monkeypatch.setenv("ENCRYPTION_RETIRED_KEYS_JSON", json.dumps(retired))
    reset_phi_codec()


async def test_mvp_218_pii_is_ciphertext_and_found_by_blind_index(us, cpm_default, phi_codec, superuser_conn) -> None:
    repo = us.mod("infrastructure.postgres_repository")
    users = repo.PostgresUserRepository()
    email = f"Alice-{uuid4().hex[:8]}@Test.Invalid"
    user = await users.save(_user(us, email))
    row = dict(await superuser_conn.fetchrow(STORED, user.user_id))
    for column in PII:
        assert row[column].startswith("enc:v1:test-k1:"), column
    assert "alice" not in repr(row).lower() and "5555550111" not in repr(row)
    assert row["email_hash"] == phi_codec.search_hash(email.lower(), purpose="users.email")
    assert row["encryption_key_id"] == "test-k1"
    found = await users.get_by_email(email.upper())
    assert (found.user_id, found.display_name, found.phone_number) == (user.user_id, "Alice Example", "+15555550111")
    assert (found.email, found.bio) == (email.lower(), "free text about me")
    with pytest.raises(repo.DuplicateEntityError) as refused:
        await users.save(_user(us, email.lower()))
    assert refused.value.__suppress_context__ is True


async def test_mvp_218_registration_stores_ciphertext_and_refuses_the_address_twice(
        us, cpm_default, superuser_conn) -> None:
    repo, ent = us.mod("infrastructure.postgres_repository"), us.mod("domain.entities")
    users, prefs, email = _users(us), repo.PostgresUserPreferencesRepository(), f"reg-{uuid4().hex[:8]}@test.invalid"

    async def signup() -> UUID:
        user = _user(us, email, phone_number=None, bio=None)
        with acting_as_user(user.user_id):
            await users.save_with_preferences(user, ent.UserPreferences(user_id=user.user_id),
                                              preferences_repository=prefs)
        return user.user_id

    row = await superuser_conn.fetchrow(STORED, uid := await signup())
    assert _plain(uid, row) == {"email": email, "display_name": "Alice Example", "phone_number": None, "bio": None}
    assert row["email"].startswith("enc:v1:") and row["display_name"].startswith("enc:v1:")
    assert (row["phone_number"], row["bio"]) == (None, None)
    with pytest.raises(repo.DuplicateEntityError):
        await signup()


async def test_mvp_218_ciphertext_cannot_move_between_users(us, cpm_default, phi_codec, superuser_conn) -> None:
    users = _users(us)
    a = await users.save(_user(us, f"a-{uuid4().hex[:8]}@test.invalid"))
    b = await users.save(_user(us, f"b-{uuid4().hex[:8]}@test.invalid"))
    await superuser_conn.execute("UPDATE users SET display_name = (SELECT display_name FROM users WHERE id = $1) "
                                 "WHERE id = $2", a.user_id, b.user_id)
    with pytest.raises(PHIDecryptError):
        await users.get_by_id(b.user_id)


async def test_mvp_218_ciphertext_cannot_move_between_columns(us, cpm_default, superuser_conn) -> None:
    users = _users(us)
    user = await users.save(_user(us, f"c-{uuid4().hex[:8]}@test.invalid"))
    await superuser_conn.execute("UPDATE users SET display_name = bio WHERE id = $1", user.user_id)
    with pytest.raises(PHIDecryptError):
        await users.get_by_id(user.user_id)


async def test_mvp_218_rows_under_a_retired_key_still_decrypt(us, cpm_default, phi_codec, superuser_conn,
                                                              monkeypatch) -> None:
    users, email = _users(us), f"r-{uuid4().hex[:8]}@test.invalid"
    user = await users.save(_user(us, email))
    email_hash = (await superuser_conn.fetchrow(STORED, user.user_id))["email_hash"]
    _rotate(monkeypatch, retired={"test-k1": "ab" * 32})
    assert (await users.get_by_id(user.user_id)).display_name == "Alice Example"
    changed = await users.update_profile(user.user_id, display_name="Rotated")
    assert (changed.display_name, changed.bio) == ("Rotated", "free text about me")
    row = await superuser_conn.fetchrow(STORED, user.user_id)
    # The key id speaks for the whole row: an operator retires test-k1 for good once no row carries it.
    for column in PII:
        assert row[column].startswith("enc:v1:test-k2:"), column
    assert (row["encryption_key_id"], row["email_hash"]) == ("test-k2", email_hash)
    _rotate(monkeypatch, retired={})
    assert _plain(user.user_id, row) == {"email": email, "display_name": "Rotated", "phone_number": "+15555550111",
                                         "bio": "free text about me"}
    assert (await users.get_by_email(email)).user_id == user.user_id


async def test_mvp_218_a_profile_change_under_the_active_key_writes_only_its_own_columns(
        us, cpm_default, superuser_conn) -> None:
    users = _users(us)
    user = await users.save(_user(us, f"o-{uuid4().hex[:8]}@test.invalid"))
    before = dict(await superuser_conn.fetchrow(STORED, user.user_id))
    await users.update_profile(user.user_id, bio="new free text")
    after = dict(await superuser_conn.fetchrow(STORED, user.user_id))
    assert {name for name in after if after[name] != before[name]} == {"bio"}
    assert after["bio"].startswith("enc:v1:") and _plain(user.user_id, after)["bio"] == "new free text"


async def test_mvp_218_a_row_that_cannot_be_read_is_not_half_rotated(us, cpm_default, superuser_conn,
                                                                     monkeypatch) -> None:
    users = _users(us)
    user = await users.save(_user(us, f"h-{uuid4().hex[:8]}@test.invalid"))
    before = dict(await superuser_conn.fetchrow("SELECT * FROM users WHERE id = $1", user.user_id))
    _rotate(monkeypatch, retired={})  # the old key was lost
    with pytest.raises(PHIDecryptError):
        await users.update_profile(user.user_id, display_name="Rotated")
    assert dict(await superuser_conn.fetchrow("SELECT * FROM users WHERE id = $1", user.user_id)) == before


async def test_mvp_218_a_change_of_a_row_with_an_unreadable_column_is_rolled_back(us, cpm_default,
                                                                                    superuser_conn) -> None:
    """The caller gets an error, so the change must not have been stored."""
    users = _users(us)
    user = await users.save(_user(us, f"u-{uuid4().hex[:8]}@test.invalid"))
    await superuser_conn.execute("UPDATE users SET bio = display_name WHERE id = $1", user.user_id)
    before = dict(await superuser_conn.fetchrow("SELECT * FROM users WHERE id = $1", user.user_id))
    with pytest.raises(PHIDecryptError):
        await users.update_profile(user.user_id, display_name="New Name")
    assert dict(await superuser_conn.fetchrow("SELECT * FROM users WHERE id = $1", user.user_id)) == before


async def test_mvp_218_an_account_that_was_only_marked_deleted_is_not_found_by_email(us, cpm_default,
                                                                                      superuser_conn) -> None:
    users, email = _users(us), f"m-{uuid4().hex[:8]}@test.invalid"
    user = await users.save(_user(us, email))
    await superuser_conn.execute("UPDATE users SET deleted_at = now() WHERE id = $1", user.user_id)
    assert await users.get_by_email(email) is None


async def test_mvp_218_parallel_profile_changes_of_a_rotated_row_keep_both(us, cpm_default, superuser_conn,
                                                                           monkeypatch) -> None:
    """The re-encryption writes columns it only read; without the row lock it would undo the other change."""
    users = _users(us)
    user = await users.save(_user(us, f"p-{uuid4().hex[:8]}@test.invalid"))
    _rotate(monkeypatch, retired={"test-k1": "ab" * 32})
    async with superuser_conn.transaction():
        await superuser_conn.execute("UPDATE users SET timezone = 'UTC' WHERE id = $1", user.user_id)
        changes = [asyncio.create_task(users.update_profile(user.user_id, display_name="Rotated")),
                   asyncio.create_task(users.update_profile(user.user_id, bio="new free text"))]
        async with asyncio.timeout(30):
            while await superuser_conn.fetchval("SELECT count(DISTINCT pid) FROM pg_locks WHERE NOT granted") < 2:
                await asyncio.sleep(0.02)
    await asyncio.gather(*changes)
    plain = _plain(user.user_id, await superuser_conn.fetchrow(STORED, user.user_id))
    assert (plain["display_name"], plain["bio"]) == ("Rotated", "new free text")


async def test_mvp_218_a_plain_dev_row_becomes_findable_with_its_first_profile_change(
        us, cpm_default, seed_user, superuser_conn) -> None:
    """Encrypting the address without its hash would leave the row guarded by neither unique index."""
    users, email = _users(us), f"old-{uuid4().hex[:8]}@test.invalid"
    uid = await seed_user(email=email, email_hash=None, role="user", status="active", locale="en-US")
    assert (await users.get_by_id(uid)).email == email
    await users.update_profile(uid, timezone="Asia/Tokyo")
    row = await superuser_conn.fetchrow(STORED, uid)
    assert row["email"].startswith("enc:v1:test-k1:") and row["encryption_key_id"] == "test-k1"
    assert (await users.get_by_email(email)).user_id == uid


async def test_mvp_218_erasure_leaves_no_trace_of_the_address_and_frees_it(us, cpm_default, phi_codec,
                                                                           superuser_conn, monkeypatch) -> None:
    users, email = _users(us), f"gone-{uuid4().hex[:8]}@test.invalid"
    user = await users.save(_user(us, email))
    _rotate(monkeypatch, retired={"test-k1": "ab" * 32})
    assert await users.anonymize(user.user_id) is True
    row = await superuser_conn.fetchrow(STORED, user.user_id)
    placeholder = f"deleted_{user.user_id}@deleted.solace-ai.com"
    assert _plain(user.user_id, row) == {"email": placeholder, "display_name": "Deleted User", "phone_number": None,
                                         "bio": None}
    assert row["email"].startswith("enc:v1:test-k2:") and row["display_name"].startswith("enc:v1:test-k2:")
    assert row["encryption_key_id"] == "test-k2"
    assert row["email_hash"] == phi_codec.search_hash(placeholder, purpose="users.email")
    assert await users.get_by_email(email) is None
    assert (await users.save(_user(us, email))).user_id != user.user_id


async def test_mvp_218_the_pager_still_gets_the_readable_clinicians(us, cpm_default, seed_user, superuser_conn) -> None:
    repo, clinician = us.mod("infrastructure.postgres_repository"), {"role": "clinician", "status": "active",
                                                                     "is_on_call": True}
    svc = us.mod("domain.service").UserService(
        user_repository=_users(us), preferences_repository=repo.PostgresUserPreferencesRepository(),
        consent_repository=repo.PostgresConsentRepository())
    good, bad = await seed_user(**clinician, phone_number="+15555550100"), await seed_user(**clinician)
    patient = await seed_user(role="user", status="active", locale="en-US")
    for one in (good, bad):
        await svc._user_repo.assign_patient_to_clinician(one, patient)

    async def spoil(user_id: UUID) -> None:
        await superuser_conn.execute("UPDATE users SET email = display_name WHERE id = $1", user_id)

    await spoil(bad)
    with structlog.testing.capture_logs() as logs:
        roster = {c.user_id: c for c in await svc.get_on_call_roster()}
        team = await svc.get_care_team(patient)
    assert good in roster and bad not in roster and roster[good].phone_e164 == "+15555550100"
    assert [c.user_id for c in team.clinicians] == [good]
    assert {(e["user_id"], e["field"]) for e in logs if e["log_level"] == "error"} == {(str(bad), "users.email")}

    await spoil(patient)
    team = await svc.get_care_team(patient)
    assert [c.user_id for c in team.clinicians] == [good]
    assert (team.display_name, team.contact_email, team.contact_phone_e164, team.crisis_contact_consent) == (
        None, None, None, False)

    await spoil(good)
    with pytest.raises(PHIDecryptError):
        await svc.get_care_team(patient)
