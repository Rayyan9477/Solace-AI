"""MVP-216: local erasure removes RLS-protected rows even with no request context, then anonymises the users row."""
from __future__ import annotations

import json
from datetime import timedelta
from uuid import uuid4

import pytest

from solace_common.request_context import acting_as_user, get_current_user_id
from solace_security.phi_codec import PHIDecryptError, get_phi_codec, reset_phi_codec

pytestmark = [pytest.mark.realinfra, pytest.mark.integration]


def _service(us, *, preferences_repository=None):
    repo, svc_mod = us.mod("infrastructure.postgres_repository"), us.mod("domain.service")
    return svc_mod.UserService(
        user_repository=repo.PostgresUserRepository(),
        preferences_repository=preferences_repository or repo.PostgresUserPreferencesRepository(),
        account_token_repository=repo.PostgresAccountTokenRepository(),
        integration_settings=svc_mod.ServiceIntegrationSettings(notification_service_url="http://127.0.0.1:9"))


async def _account(svc):
    return (await svc.create_user(email=f"del-{uuid4().hex[:8]}@test.invalid", password_hash="argon2-synthetic",
                                  display_name="Del")).user.user_id


async def _rows(conn, uid) -> dict[str, int]:
    return {table: await conn.fetchval(f"SELECT count(*) FROM {table} WHERE {where}", uid)  # noqa: S608
            for table, where in (("user_preferences", "user_id = $1"), ("account_tokens", "user_id = $1"),
                                 ("clinician_patient_assignments", "patient_id = $1 OR clinician_id = $1"))}


GONE = {"user_preferences": 0, "account_tokens": 0, "clinician_patient_assignments": 0}


async def test_mvp_216_delete_user_erases_rls_rows_without_request_context(us, cpm_default, superuser_conn) -> None:
    repo, svc_mod = us.mod("infrastructure.postgres_repository"), us.mod("domain.service")
    tokens = repo.PostgresAccountTokenRepository()
    svc = svc_mod.UserService(user_repository=repo.PostgresUserRepository(),
                              preferences_repository=repo.PostgresUserPreferencesRepository(),
                              account_token_repository=tokens,
                              integration_settings=svc_mod.ServiceIntegrationSettings(notification_service_url="http://127.0.0.1:9"))
    uid = (await svc.create_user(email=f"del-{uuid4().hex[:8]}@test.invalid", password_hash="argon2-synthetic",
                                 display_name="Del")).user.user_id
    await tokens.issue(uid, "account_setup", timedelta(hours=1))
    assert get_current_user_id() is None
    assert (await svc.delete_user(uid, reason="user_request")).success is True
    assert await superuser_conn.fetchval("SELECT count(*) FROM user_preferences WHERE user_id = $1", uid) == 0
    assert await superuser_conn.fetchval("SELECT count(*) FROM account_tokens WHERE user_id = $1", uid) == 0
    row = await superuser_conn.fetchrow("SELECT deleted_at, status FROM users WHERE id = $1", uid)
    assert row["deleted_at"] is not None and row["status"] == "inactive"


# --- Beyond the brief's block ---


async def test_mvp_216_a_store_failure_leaves_the_users_row_untouched_and_the_retry_completes(
        us, cpm_default, superuser_conn, seed_user) -> None:
    class _Flaky(us.mod("infrastructure.postgres_repository").PostgresUserPreferencesRepository):
        failures = 1

        async def delete(self, user_id) -> bool:
            if self.failures:
                self.failures -= 1
                raise RuntimeError("transient")
            return await super().delete(user_id)

    svc = _service(us, preferences_repository=_Flaky())
    uid = await _account(svc)
    clinician, patient = await seed_user(role="clinician", status="active"), await seed_user()
    await svc._user_repo.assign_patient_to_clinician(clinician, uid)
    await svc._user_repo.assign_patient_to_clinician(uid, patient)
    await svc._user_repo.assign_patient_to_clinician(clinician, patient)
    before = dict(await superuser_conn.fetchrow("SELECT * FROM users WHERE id = $1", uid))

    first = await svc.delete_user(uid)
    assert (first.success, first.error_code) == (False, "DELETE_FAILED")
    assert dict(await superuser_conn.fetchrow("SELECT * FROM users WHERE id = $1", uid)) == before
    assert await _rows(superuser_conn, uid) == GONE | {"user_preferences": 1}

    assert (await svc.delete_user(uid)).success is True
    assert await _rows(superuser_conn, uid) == GONE
    assert await svc._user_repo.get_by_id(uid) is None
    assert await svc._user_repo.get_assigned_patients(clinician) == [patient]


async def test_mvp_216_an_account_under_a_lost_key_is_erased(us, cpm_default, superuser_conn, monkeypatch) -> None:
    svc = _service(us)
    uid = await _account(svc)
    monkeypatch.setenv("ENCRYPTION_MASTER_KEY", "cd" * 32)
    monkeypatch.setenv("ENCRYPTION_KEY_ID", "test-k2")
    monkeypatch.setenv("ENCRYPTION_RETIRED_KEYS_JSON", json.dumps({}))
    reset_phi_codec()
    with pytest.raises(PHIDecryptError):
        await svc._user_repo.get_by_id(uid)

    assert (await svc.delete_user(uid)).success is True
    assert await _rows(superuser_conn, uid) == GONE
    row = await superuser_conn.fetchrow("SELECT email, display_name, phone_number, bio, status, deleted_at, "
                                        "encryption_key_id FROM users WHERE id = $1", uid)
    assert get_phi_codec().decrypt(row["display_name"], field="users.display_name", owner_id=uid) == "Deleted User"
    assert (row["phone_number"], row["bio"], row["status"], row["encryption_key_id"]) == (
        None, None, "inactive", "test-k2")
    assert row["deleted_at"] is not None
    assert (await svc.delete_user(uid)).error_code == "USER_NOT_FOUND"


async def test_mvp_216_consent_records_are_kept(us, cpm_default, superuser_conn) -> None:
    """D-24: the consent history is the audit trail and stays."""
    repo, types = us.mod("infrastructure.postgres_repository"), us.mod("domain.value_objects")
    svc = _service(us)
    svc._consent_repo = repo.PostgresConsentRepository()
    uid = await _account(svc)
    with acting_as_user(uid):
        assert (await svc.record_consent(uid, types.ConsentType.TERMS_OF_SERVICE, True, "1.0")).success is True
    assert (await svc.delete_user(uid)).success is True
    assert await superuser_conn.fetchval("SELECT count(*) FROM consent_records WHERE user_id = $1", uid) == 1


async def test_mvp_216_nothing_is_written_for_a_deleted_account(us, cpm_default, superuser_conn) -> None:
    """Fix round 1: the access token outlives the account, the users row is retained, so the foreign keys hold."""
    repo, types = us.mod("infrastructure.postgres_repository"), us.mod("domain.value_objects")
    svc = _service(us)
    svc._consent_repo = repo.PostgresConsentRepository()
    uid = await _account(svc)
    with acting_as_user(uid):
        assert (await svc.update_preferences(uid, theme="dark")).success is True
        assert (await svc.delete_user(uid)).success is True
        assert (await svc.update_preferences(uid)).error_code == "USER_NOT_FOUND"
        assert (await svc.update_preferences(uid, theme="dark")).error_code == "USER_NOT_FOUND"
        refused = await svc.record_consent(uid, types.ConsentType.TERMS_OF_SERVICE, True, "1.0")
        assert refused.error_code == "USER_NOT_FOUND"
    assert await _rows(superuser_conn, uid) == GONE
    assert await superuser_conn.fetchval("SELECT count(*) FROM consent_records WHERE user_id = $1", uid) == 0
