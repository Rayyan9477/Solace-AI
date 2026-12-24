"""MVP-216: a failed erasure leaves the account live; the retry finishes the job."""
from __future__ import annotations

from datetime import timedelta
from types import SimpleNamespace
from uuid import UUID, uuid4

import pytest
import structlog
from fastapi import HTTPException
from fixtures import (
    InMemoryAccountTokenRepository,
    InMemoryConsentRepository,
    InMemoryUserPreferencesRepository,
    InMemoryUserRepository,
)

from solace_common.request_context import acting_as_user, get_current_user_id
from solace_security.phi_codec import PHIConfigError, PHIDecryptError
from src import api
from src.domain import service as service_module
from src.domain.entities import User, UserPreferences
from src.domain.erasure import build_user_data_erasure
from src.domain.service import UserService
from src.domain.value_objects import ConsentType
from src.infrastructure.repository import RepositoryError

SECRET_TEXT = "db-internal hunter2 erase@example.com"


class _FlakyPrefs(InMemoryUserPreferencesRepository):
    def __init__(self) -> None:
        super().__init__()
        self.calls, self.contexts = 0, []

    async def delete(self, user_id) -> bool:
        self.calls += 1
        self.contexts.append(get_current_user_id())
        if self.calls == 1:
            raise RuntimeError(SECRET_TEXT)
        return await super().delete(user_id)


class _RecordingUsers(InMemoryUserRepository):
    """Can fail to anonymise once, can lose the row, and can refuse to read it."""

    def __init__(self, *, read_error: Exception | None = None, anonymize_errors: int = 0) -> None:
        super().__init__()
        self.read_error, self.anonymize_errors, self.anonymized = read_error, anonymize_errors, 0

    async def get_by_id(self, user_id: UUID) -> User | None:
        if self.read_error is not None:
            raise self.read_error
        return await super().get_by_id(user_id)

    async def anonymize(self, user_id: UUID) -> bool:
        if self.anonymize_errors:
            self.anonymize_errors -= 1
            raise RepositoryError("The user could not be changed")
        self.anonymized += 1
        return await super().anonymize(user_id)


async def _account(users: InMemoryUserRepository, prefs: InMemoryUserPreferencesRepository) -> UUID:
    user = await users.save(User(email="erase@example.com", password_hash="h", display_name="Erase Me"))
    await prefs.save(UserPreferences(user_id=user.user_id))
    return user.user_id


@pytest.fixture
def logs(monkeypatch: pytest.MonkeyPatch):
    from solace_infrastructure.gdpr import erasure as shared_erasure

    with structlog.testing.capture_logs() as captured:
        for module in (service_module, shared_erasure):
            monkeypatch.setattr(module, "logger", structlog.get_logger(module.__name__))
        yield captured


@pytest.mark.asyncio
async def test_mvp_216_failed_erasure_keeps_the_account_and_the_retry_completes() -> None:
    users, prefs = InMemoryUserRepository(), _FlakyPrefs()
    user = await users.save(User(email="erase@example.com", password_hash="h", display_name="Erase Me"))
    await prefs.save(UserPreferences(user_id=user.user_id))
    svc = UserService(user_repository=users, preferences_repository=prefs)
    first = await svc.delete_user(user.user_id, reason="user_request")
    assert (first.success, first.error_code) == (False, "DELETE_FAILED")
    live = await users.get_by_id(user.user_id)
    assert live is not None and live.email == "erase@example.com" and live.deleted_at is None
    second = await svc.delete_user(user.user_id, reason="user_request")
    assert second.success is True
    assert await prefs.get_by_user_id(user.user_id) is None and await users.get_by_id(user.user_id) is None
    assert prefs.contexts == [str(user.user_id), str(user.user_id)]


def test_mvp_216_users_row_is_not_an_erasure_store() -> None:
    erasure = build_user_data_erasure(InMemoryUserRepository(), InMemoryUserPreferencesRepository())
    assert erasure.store_names == ("user_preferences", "clinician_assignments")


# --- Beyond the brief's block: the W3 readiness section and the WS-14.6 and WS-14.10 hand-offs ---


def test_mvp_216_account_tokens_are_a_store_when_the_repository_is_given() -> None:
    erasure = build_user_data_erasure(
        InMemoryUserRepository(), InMemoryUserPreferencesRepository(),
        account_token_repository=InMemoryAccountTokenRepository())
    assert erasure.store_names == ("user_preferences", "clinician_assignments", "account_tokens")


@pytest.mark.asyncio
async def test_mvp_216_the_users_tokens_are_deleted_and_nobody_elses() -> None:
    users, prefs, tokens = InMemoryUserRepository(), InMemoryUserPreferencesRepository(), InMemoryAccountTokenRepository()
    uid, other = await _account(users, prefs), uuid4()
    for owner in (uid, uid, other):
        await tokens.issue(owner, "email_verification", timedelta(hours=1))
    svc = UserService(user_repository=users, preferences_repository=prefs, account_token_repository=tokens)
    assert (await svc.delete_user(uid)).success is True
    assert [row["user_id"] for row in tokens.rows().values()] == [other]


@pytest.mark.asyncio
async def test_mvp_216_the_erasure_runs_as_the_erased_user_not_as_the_caller() -> None:
    users, prefs, admin = InMemoryUserRepository(), _FlakyPrefs(), uuid4()
    prefs.calls = 1  # no failure
    uid = await _account(users, prefs)
    with acting_as_user(admin):
        result = await UserService(user_repository=users, preferences_repository=prefs).delete_user(uid)
        assert get_current_user_id() == str(admin)
    assert result.success is True and prefs.contexts == [str(uid)]


@pytest.mark.asyncio
async def test_mvp_216_a_failed_last_step_is_not_reported_as_done_and_the_retry_completes(logs) -> None:
    users, prefs = _RecordingUsers(anonymize_errors=1), InMemoryUserPreferencesRepository()
    uid = await _account(users, prefs)
    svc = UserService(user_repository=users, preferences_repository=prefs)
    first = await svc.delete_user(uid)
    assert (first.success, first.error_code) == (False, "DELETE_FAILED")
    assert svc.get_statistics()["users_deleted"] == 0
    assert (await users.get_by_id(uid)).email == "erase@example.com"
    assert not [e for e in logs if e["event"] in ("gdpr_erasure_audit", "user_deleted")]
    assert (await svc.delete_user(uid)).success is True
    assert await users.get_by_id(uid) is None and svc.get_statistics()["users_deleted"] == 1
    (audit,) = (e for e in logs if e["event"] == "gdpr_erasure_audit")
    assert audit["stores"] == {"user_preferences": 0, "clinician_assignments": 0, "user_profile": 1}
    assert audit["total_deleted"] == 1


@pytest.mark.asyncio
async def test_mvp_216_a_row_that_vanished_during_the_erasure_is_not_found() -> None:
    users = InMemoryUserRepository()

    class _LosesTheRow(InMemoryUserPreferencesRepository):
        async def delete(self, user_id) -> bool:
            await users.delete(user_id)
            return await super().delete(user_id)

    prefs = _LosesTheRow()
    uid = await _account(users, prefs)
    svc = UserService(user_repository=users, preferences_repository=prefs)
    result = await svc.delete_user(uid)
    assert (result.success, result.error_code) == (False, "USER_NOT_FOUND")
    assert svc.get_statistics()["users_deleted"] == 0


@pytest.mark.asyncio
async def test_mvp_216_an_account_that_cannot_be_decrypted_is_erased() -> None:
    users, prefs = _RecordingUsers(), InMemoryUserPreferencesRepository()
    uid = await _account(users, prefs)
    users.read_error = PHIDecryptError("unknown key id test-k0")
    result = await UserService(user_repository=users, preferences_repository=prefs).delete_user(uid)
    assert result.success is True and users.anonymized == 1
    assert await prefs.get_by_user_id(uid) is None


@pytest.mark.asyncio
@pytest.mark.parametrize("error", [PHIConfigError("no key"), RepositoryError("down")], ids=["no-codec", "database"])
async def test_mvp_216_an_account_that_cannot_be_looked_up_is_left_alone(error) -> None:
    """Without a codec the last step cannot run; without a lookup nobody knows whether the account exists."""
    users, prefs = _RecordingUsers(read_error=error), InMemoryUserPreferencesRepository()
    uid = await _account(users, prefs)
    result = await UserService(user_repository=users, preferences_repository=prefs).delete_user(uid)
    assert (result.success, result.error_code) == (False, "DELETE_FAILED")
    assert users.anonymized == 0 and await prefs.get_by_user_id(uid) is not None


@pytest.mark.asyncio
async def test_mvp_216_a_store_error_is_logged_by_type_and_never_by_its_text(logs) -> None:
    users, prefs = InMemoryUserRepository(), _FlakyPrefs()
    uid = await _account(users, prefs)
    result = await UserService(user_repository=users, preferences_repository=prefs).delete_user(uid)
    assert (result.success, result.error) == (False, "Account deletion failed")
    (failed,) = (e for e in logs if e["event"] == "erasure_store_failed")
    assert (failed["store"], failed["error_type"]) == ("user_preferences", "RuntimeError")
    for private in SECRET_TEXT.split():
        assert private not in repr(logs)


# --- Fix round 1: an access token outlives the account, and no later deletion removes what it writes ---


@pytest.mark.asyncio
@pytest.mark.parametrize("updates", [{}, {"theme": "dark"}], ids=["read-default", "update"])
async def test_mvp_216_no_preferences_are_written_for_a_deleted_account(updates) -> None:
    users, prefs = InMemoryUserRepository(), InMemoryUserPreferencesRepository()
    uid = await _account(users, prefs)
    svc = UserService(user_repository=users, preferences_repository=prefs)
    assert (await svc.delete_user(uid)).success is True
    result = await svc.update_preferences(uid, **updates)
    assert (result.success, result.preferences, result.error_code) == (False, None, "USER_NOT_FOUND")
    assert await prefs.get_by_user_id(uid) is None


@pytest.mark.asyncio
async def test_mvp_216_reading_the_preferences_of_a_deleted_account_is_404_and_writes_nothing() -> None:
    users, prefs = InMemoryUserRepository(), InMemoryUserPreferencesRepository()
    uid = await _account(users, prefs)
    svc = UserService(user_repository=users, preferences_repository=prefs)
    assert (await svc.delete_user(uid)).success is True
    with pytest.raises(HTTPException) as refused:
        await api.get_preferences(current_user=SimpleNamespace(user_id=uid), user_service=svc)
    assert refused.value.status_code == 404 and await prefs.get_by_user_id(uid) is None


@pytest.mark.asyncio
@pytest.mark.parametrize("granted", [True, False])
async def test_mvp_216_no_consent_is_recorded_for_a_deleted_account(granted) -> None:
    """D-24 keeps the consent history, so a row written now, with its IP address, would stay for good."""
    users, prefs, consents = InMemoryUserRepository(), InMemoryUserPreferencesRepository(), InMemoryConsentRepository()
    uid = await _account(users, prefs)
    svc = UserService(user_repository=users, preferences_repository=prefs, consent_repository=consents)
    assert (await svc.record_consent(uid, ConsentType.TERMS_OF_SERVICE, True, "1.0")).success is True
    assert (await svc.delete_user(uid)).success is True
    result = await svc.record_consent(uid, ConsentType.TERMS_OF_SERVICE, granted, "1.0", ip_address="192.0.2.1")
    assert (result.success, result.consent, result.error_code) == (False, None, "USER_NOT_FOUND")
    assert len(await consents.get_by_user_id(uid)) == 1


@pytest.mark.asyncio
async def test_mvp_216_an_unreadable_account_can_still_change_preferences_and_consent() -> None:
    """Neither needs the account's PII, and a lost key must not stop anyone from withdrawing consent."""
    users, prefs, consents = _RecordingUsers(), InMemoryUserPreferencesRepository(), InMemoryConsentRepository()
    uid = await _account(users, prefs)
    users.read_error = PHIDecryptError("unknown key id test-k0")
    svc = UserService(user_repository=users, preferences_repository=prefs, consent_repository=consents)
    assert (await svc.update_preferences(uid, theme="dark")).preferences.theme == "dark"
    assert (await svc.record_consent(uid, ConsentType.TERMS_OF_SERVICE, False, "1.0")).success is True


@pytest.mark.asyncio
async def test_mvp_216_nothing_is_written_when_the_account_cannot_be_looked_up() -> None:
    users = _RecordingUsers(read_error=RepositoryError("down"))
    prefs, consents, uid = InMemoryUserPreferencesRepository(), InMemoryConsentRepository(), uuid4()
    svc = UserService(user_repository=users, preferences_repository=prefs, consent_repository=consents)
    assert (await svc.update_preferences(uid, theme="dark")).error_code == "UPDATE_FAILED"
    assert (await svc.record_consent(uid, ConsentType.TERMS_OF_SERVICE, True, "1.0")).error_code == "RECORD_FAILED"
    assert await prefs.get_by_user_id(uid) is None and await consents.get_by_user_id(uid) == []
