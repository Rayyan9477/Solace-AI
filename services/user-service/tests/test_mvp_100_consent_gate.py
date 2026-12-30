"""MVP-100: required consents gate chat through the cns claim; revoking one ends sessions and emits an event."""
from __future__ import annotations

from datetime import UTC, datetime, timedelta
from types import SimpleNamespace
from uuid import UUID, uuid4

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from fixtures import (
    InMemoryConsentRepository,
    InMemoryUserPreferencesRepository,
    InMemoryUserRepository,
)
from identity_testkit import SECRET, bearer, build_identity_app, client_for, login, seed_user
from pydantic import ValidationError
from runtime_fakes import fake_runtime
from structlog.testing import capture_logs

import src.domain as domain
import src.main as main
from solace_common.request_context import acting_as_user, get_current_user_id
from solace_events.errors import EventPublishError
from solace_infrastructure.runtime.http import install_exception_handlers
from solace_security import middleware as security_middleware
from solace_security.auth import AuthSettings, InMemoryTokenBlacklist, JWTManager
from src.api import router as api_router
from src.api_deps import get_current_user, get_session_revoker
from src.domain.consent import ConsentPolicySettings, ConsentStatus, evaluate_consent_status
from src.domain.entities import User
from src.domain.service import UserService
from src.domain.value_objects import REQUIRED_CONSENTS, ConsentRecord, ConsentType
from src.infrastructure.jwt_service import IdentityBackendUnavailable

CONSENT = "/api/v1/users/me/consent"
VERSION_VARIABLE = "USER_SERVICE_CONSENT_DOCUMENT_VERSION"
SECRET_TEXT = "postgresql://solace:hunter2@db alice@example.com"
NOW = datetime(2026, 12, 1, 12, 0, tzinfo=UTC)
ALL_REQUIRED = {"terms_of_service", "privacy_policy", "data_processing", "ai_companion_disclosure", "age_18_or_older"}


class _Plane:
    def __init__(self, error: Exception | None = None) -> None:
        self.published, self.error = [], error

    async def publish(self, event, *, conn=None):
        if self.error is not None:
            raise self.error
        self.published.append(event)
        return event.metadata.event_id


class _Revoker:
    def __init__(self, *errors: Exception) -> None:
        self.calls, self.errors = [], list(errors)

    async def revoke_all(self, user_id, *, reason, caller=None) -> int:
        self.calls.append((user_id, reason, caller))
        if self.errors:
            raise self.errors.pop(0)
        return 1


async def _svc(plane=None, **kwargs) -> tuple[UserService, UUID]:
    """A service and the id of one live account in it."""
    users = InMemoryUserRepository()
    user = await users.save(User(email="alice@example.com", password_hash="h", display_name="Alice"))
    kwargs.setdefault("consent_repository", InMemoryConsentRepository())
    return UserService(user_repository=users, preferences_repository=InMemoryUserPreferencesRepository(),
                       event_plane=plane, **kwargs), user.user_id


async def _grant_all(svc: UserService, uid: UUID, version: str = "1.0") -> None:
    for consent in REQUIRED_CONSENTS:
        assert (await svc.record_consent(uid, consent, True, version)).success is True


def _record(consent_type=ConsentType.PRIVACY_POLICY, granted=True, version="1.0", *, days_ago=1.0, expires_at=None):
    return ConsentRecord(consent_id=uuid4(), user_id=uuid4(), consent_type=consent_type, granted=granted,
                         version=version, granted_at=NOW - timedelta(days=days_ago), expires_at=expires_at)


def _others() -> list[ConsentRecord]:
    """A valid grant of every required type but the privacy policy."""
    return [_record(kind) for kind in REQUIRED_CONSENTS if kind is not ConsentType.PRIVACY_POLICY]


# --- The rule ---


def test_mvp_100_the_required_consents_are_the_four_of_d23_and_the_age() -> None:
    assert {c.value for c in REQUIRED_CONSENTS} == ALL_REQUIRED
    assert {c for c in ConsentType if c.is_required()} == set(REQUIRED_CONSENTS)
    assert ConsentType.CRISIS_CONTACT.is_required() is False


@pytest.mark.parametrize(("privacy", "ok"), [
    pytest.param([], False, id="never-given"),
    pytest.param([_record()], True, id="granted"),
    pytest.param([_record(granted=False)], False, id="only-a-revocation"),
    pytest.param([_record(days_ago=3), _record(granted=False, days_ago=2)], False, id="revoked-after-a-grant"),
    pytest.param([_record(granted=False, days_ago=3), _record(days_ago=2)], True, id="granted-again"),
    pytest.param([_record(days_ago=2), _record(granted=False, days_ago=2)], False, id="a-tie-counts-as-revoked"),
    pytest.param([_record(version="0.9")], False, id="older-document"),
    pytest.param([_record(version="1.1")], False, id="newer-document"),
    pytest.param([_record(version="1.0", days_ago=3), _record(version="0.9", days_ago=2)], False,
                 id="the-latest-grant-is-for-another-document"),
    pytest.param([_record(expires_at=NOW)], False, id="expired"),
    pytest.param([_record(expires_at=NOW + timedelta(seconds=1))], True, id="not-yet-expired"),
    pytest.param([_record(days_ago=3), _record(days_ago=2, expires_at=NOW - timedelta(days=1))], False,
                 id="an-older-grant-does-not-come-back-after-the-latest-expired"),
])
def test_mvp_100_only_the_latest_record_of_a_type_counts(privacy, ok) -> None:
    expected = ConsentStatus(ok=ok, version="1.0", missing=() if ok else ("privacy_policy",))
    for records in (privacy + _others(), _others() + privacy[::-1]):  # whatever order they come in
        assert evaluate_consent_status(iter(records), document_version="1.0", now=NOW) == expected


def test_mvp_100_expiry_is_judged_now_unless_a_time_is_given() -> None:
    lapsed = [_record(kind, expires_at=datetime.now(UTC) - timedelta(seconds=1)) for kind in REQUIRED_CONSENTS]
    assert evaluate_consent_status(lapsed, document_version="1.0").ok is False
    assert evaluate_consent_status(lapsed, document_version="1.0", now=NOW - timedelta(days=30)).ok is True


# --- The document version ---


@pytest.mark.parametrize("version", ["1.0", "2.1.3", "1." + "1" * 18])
def test_mvp_100_the_document_version_comes_from_the_environment(monkeypatch, version) -> None:
    monkeypatch.setenv(VERSION_VARIABLE, version)
    assert ConsentPolicySettings().document_version == version


@pytest.mark.parametrize("version", ["", "2", "v1.0", "1.0\n", " 1.0", "2026-10", "1.0.0.0", "1." + "1" * 19])
def test_mvp_100_a_version_no_record_can_hold_is_refused(monkeypatch, version) -> None:
    monkeypatch.setenv(VERSION_VARIABLE, version)
    with pytest.raises(ValidationError):
        ConsentPolicySettings()


@pytest.mark.asyncio
async def test_mvp_100_the_service_starts_with_the_configured_version_and_refuses_an_invalid_one(monkeypatch) -> None:
    monkeypatch.setenv(VERSION_VARIABLE, "2.0")
    state = await main.build_user_service_state(fake_runtime(), FastAPI())
    assert state.user_service._consent_policy.document_version == "2.0"
    monkeypatch.setenv(VERSION_VARIABLE, "latest")
    with pytest.raises(ValidationError):
        await main.build_user_service_state(fake_runtime(), FastAPI())


# --- UserService ---


@pytest.mark.asyncio
async def test_mvp_100_claim_is_ok_only_with_every_required_consent_at_the_current_version() -> None:
    svc, uid = await _svc()
    status = await svc.get_consent_status(uid)
    assert status.ok is False and set(status.missing) == ALL_REQUIRED
    stale = await svc.record_consent(uid, ConsentType.TERMS_OF_SERVICE, True, "0.9")
    assert (stale.success, stale.error_code) == (False, "CONSENT_VERSION_MISMATCH")
    assert await svc.get_consent_records(uid) == []
    for consent in REQUIRED_CONSENTS:
        assert await svc.get_consent_claim(uid) == {"ok": False, "version": "1.0"}
        assert (await svc.record_consent(uid, consent, True, "1.0")).success is True
    assert await svc.get_consent_claim(uid) == {"ok": True, "version": "1.0"}
    await svc.record_consent(uid, ConsentType.PRIVACY_POLICY, False, "1.0")
    assert await svc.get_consent_claim(uid) == {"ok": False, "version": "1.0"}
    assert (await svc.get_consent_status(uid)).missing == ("privacy_policy",)


@pytest.mark.asyncio
async def test_mvp_100_a_new_document_version_asks_everyone_again() -> None:
    consents = InMemoryConsentRepository()
    svc, uid = await _svc(consent_repository=consents)
    await _grant_all(svc, uid)
    svc._consent_policy = ConsentPolicySettings(document_version="2.0")
    assert await svc.get_consent_claim(uid) == {"ok": False, "version": "2.0"}
    assert (await svc.record_consent(uid, ConsentType.PRIVACY_POLICY, True, "1.0")).error_code == (
        "CONSENT_VERSION_MISMATCH")
    await _grant_all(svc, uid, "2.0")
    assert await svc.get_consent_claim(uid) == {"ok": True, "version": "2.0"}


@pytest.mark.asyncio
async def test_mvp_100_a_revocation_and_an_optional_consent_take_any_version() -> None:
    svc, uid = await _svc()
    await _grant_all(svc, uid)
    assert (await svc.record_consent(uid, ConsentType.CRISIS_CONTACT, True, "0.9")).success is True
    assert (await svc.get_consent_status(uid)).ok is True
    assert (await svc.record_consent(uid, ConsentType.DATA_PROCESSING, False, "0.9")).success is True
    assert (await svc.get_consent_status(uid)).missing == ("data_processing",)


@pytest.mark.asyncio
async def test_mvp_100_the_status_is_read_as_the_user_even_when_nobody_is_signed_in() -> None:
    """Row level security shows no rows to an unset or another user, so login would mint ``ok: false`` for everybody."""
    class _Consents(InMemoryConsentRepository):
        def __init__(self) -> None:
            super().__init__()
            self.read_as = []

        async def get_by_user_id(self, user_id):
            self.read_as.append(get_current_user_id())
            return await super().get_by_user_id(user_id)

    consents, other = _Consents(), uuid4()
    svc, uid = await _svc(consent_repository=consents)
    await svc.get_consent_claim(uid)
    with acting_as_user(other):
        await svc.get_consent_status(uid)
        assert get_current_user_id() == str(other)
    assert consents.read_as == [str(uid)] * 2 and get_current_user_id() is None


@pytest.mark.asyncio
async def test_mvp_100_no_consent_store_is_no_consent_and_a_failed_read_is_an_error() -> None:
    svc, uid = await _svc(consent_repository=None)
    assert await svc.get_consent_claim(uid) == {"ok": False, "version": "1.0"}

    class _Down(InMemoryConsentRepository):
        async def get_by_user_id(self, user_id):
            raise ConnectionError("down")

    svc, uid = await _svc(consent_repository=_Down())
    with pytest.raises(ConnectionError):
        await svc.get_consent_claim(uid)


# --- Events ---


@pytest.mark.asyncio
@pytest.mark.parametrize(("granted", "action"), [(False, "revoked"), (True, "granted")])
async def test_mvp_100_consent_changes_emit_an_event_without_free_text(granted, action) -> None:
    plane = _Plane()
    svc, uid = await _svc(plane)
    assert (await svc.record_consent(uid, ConsentType.PRIVACY_POLICY, granted, "1.0", ip_address="192.0.2.1",
                                     user_agent="synthetic-agent")).success is True
    [event] = plane.published
    assert (event.event_type, event.user_id, event.consent_type, event.action) == (
        "user.consent_changed", uid, "privacy_policy", action)
    assert event.metadata.source_service == "user-service"
    assert "192.0.2.1" not in repr(event) and "synthetic-agent" not in repr(event)


@pytest.mark.asyncio
async def test_mvp_100_a_change_that_was_not_stored_emits_nothing() -> None:
    class _ReadOnly(InMemoryConsentRepository):
        async def save(self, consent):
            raise ConnectionError(SECRET_TEXT)

    plane = _Plane()
    svc, uid = await _svc(plane, consent_repository=_ReadOnly())
    assert (await svc.record_consent(uid, ConsentType.PRIVACY_POLICY, False, "1.0")).error_code == "RECORD_FAILED"
    svc, uid = await _svc(plane)
    await svc.record_consent(uid, ConsentType.PRIVACY_POLICY, True, "0.9")
    assert (await svc.record_consent(uuid4(), ConsentType.PRIVACY_POLICY, True, "1.0")).error_code == "USER_NOT_FOUND"
    assert plane.published == []


@pytest.mark.asyncio
async def test_mvp_100_a_failed_publish_keeps_the_record_and_logs_ids_only() -> None:
    svc, uid = await _svc(_Plane(EventPublishError(SECRET_TEXT)))
    with capture_logs() as logs:
        result = await svc.record_consent(uid, ConsentType.PRIVACY_POLICY, False, "1.0")
    assert result.success is True and result.consent is not None
    assert [r.granted for r in await svc.get_consent_records(uid)] == [False]
    [line] = [entry for entry in logs if entry["event"] == "consent_event_publish_failed"]
    assert line == {"event": "consent_event_publish_failed", "log_level": "error", "user_id": str(uid),
                    "consent_id": str(result.consent.consent_id), "error_type": "EventPublishError"}
    assert SECRET_TEXT not in repr(logs)


# --- POST /users/me/consent ---


async def _client(revoker: _Revoker) -> tuple[TestClient, UserService, UUID, UUID]:
    svc, uid = await _svc()
    sid = uuid4()
    app = FastAPI()
    app.include_router(api_router, prefix="/api/v1")
    app.state.service = SimpleNamespace(user_service=svc)
    app.dependency_overrides[get_current_user] = lambda: SimpleNamespace(user_id=uid, role="user", session_id=sid)
    app.dependency_overrides[get_session_revoker] = lambda: revoker
    return TestClient(app), svc, uid, sid


def _body(consent_type: str, granted: bool, version: str = "1.0") -> dict[str, object]:
    return {"consent_type": consent_type, "granted": granted, "version": version}


@pytest.mark.asyncio
@pytest.mark.parametrize("consent_type", sorted(ALL_REQUIRED))
async def test_mvp_100_revoking_a_required_consent_ends_sessions(consent_type) -> None:
    revoker = _Revoker()
    client, _, uid, sid = await _client(revoker)
    assert client.post(CONSENT, json=_body(consent_type, False)).status_code == 201
    assert revoker.calls == [(uid, "consent_revoked", sid)]


@pytest.mark.asyncio
async def test_mvp_100_a_grant_an_optional_consent_and_a_refused_change_end_no_session() -> None:
    revoker = _Revoker()
    client, _, _, _ = await _client(revoker)
    assert client.post(CONSENT, json=_body("privacy_policy", True)).status_code == 201
    assert client.post(CONSENT, json=_body("marketing_communications", False)).status_code == 201
    assert client.post(CONSENT, json=_body("crisis_contact", False)).status_code == 201
    assert client.post(CONSENT, json=_body("privacy_policy", False, "not a version")).status_code == 400
    assert revoker.calls == []


@pytest.mark.asyncio
@pytest.mark.parametrize(("sent", "current"), [("0.9", "1.0"), ("1.0", "2.0"), (None, "2.0.1"), ("not a version", "2.0")])
async def test_mvp_100_a_stale_grant_is_refused_and_told_the_current_version(sent, current) -> None:
    """Without the version in the answer, a client that was built before a new one could never consent again."""
    client, svc, uid, _ = await _client(_Revoker())
    install_exception_handlers(client.app, main.SPEC)  # the envelope of the running service drops unknown keys
    svc._consent_policy = ConsentPolicySettings(document_version=current)
    body = _body("terms_of_service", True)
    body.pop("version") if sent is None else body.update(version=sent)
    refused = client.post(CONSENT, json=body)
    assert refused.status_code == 400
    error = refused.json()["error"]
    assert (error["code"], error["message"]) == (
        "CONSENT_VERSION_MISMATCH",
        f"This is not the current version of the document. The current version is {current}. "
        "Read that version and accept it")
    assert await svc.get_consent_records(uid) == []
    assert client.post(CONSENT, json=_body("terms_of_service", True, current)).status_code == 201


@pytest.mark.asyncio
@pytest.mark.parametrize("error", [IdentityBackendUnavailable("session_revocation", "RedisError"),
                                   ConnectionError(SECRET_TEXT)])
async def test_mvp_100_a_failed_revocation_says_the_change_is_stored_and_can_be_repeated(error) -> None:
    revoker = _Revoker(error)
    client, svc, uid, sid = await _client(revoker)
    with capture_logs() as logs:
        failed = client.post(CONSENT, json=_body("privacy_policy", False))
    assert failed.status_code == 503
    assert failed.json() == {"detail": {
        "code": "SESSION_REVOCATION_FAILED",
        "message": "Your choice was saved, but your sessions could not be ended. Send the same request again"}}
    [line] = [entry for entry in logs if entry["event"] == "consent_session_revocation_failed"]
    assert line == {"event": "consent_session_revocation_failed", "log_level": "error", "user_id": str(uid),
                    "error_type": type(error).__name__}
    assert SECRET_TEXT not in repr(logs)
    assert client.post(CONSENT, json=_body("privacy_policy", False)).status_code == 201
    assert [r.granted for r in await svc.get_consent_records(uid)] == [False, False]
    assert revoker.calls == [(uid, "consent_revoked", sid)] * 2


@pytest.mark.asyncio
async def test_mvp_100_a_revocation_stops_every_device_and_the_user_can_sign_in_and_consent_again(monkeypatch) -> None:
    """The access tokens that are already out stop too; without that, chat would go on until they expire."""
    # The audit of GET /users/me/consent verifies the token with the shared solace_security manager too (WS-14.18).
    manager = JWTManager(AuthSettings(secret_key=SECRET), token_blacklist=InMemoryTokenBlacklist())
    monkeypatch.setattr(security_middleware, "_get_jwt_manager", lambda: manager)
    app, state = build_identity_app()
    app.include_router(api_router, prefix="/api/v1")
    user = await seed_user(state)
    await _grant_all(state.user_service, user.user_id)
    async with client_for(app) as client:
        phone, laptop = await login(client), await login(client)
        revoked = await client.post(CONSENT, json=_body("ai_companion_disclosure", False),
                                    headers=bearer(phone["access_token"]))
        assert revoked.status_code == 201, revoked.text
        for tokens in (phone, laptop):
            assert (await client.get(CONSENT, headers=bearer(tokens["access_token"]))).status_code == 401
            refresh = await client.post("/api/v1/auth/refresh", json={"refresh_token": tokens["refresh_token"]})
            assert refresh.status_code == 401
        assert (await state.user_service.get_consent_status(user.user_id)).missing == ("ai_companion_disclosure",)
        again = bearer((await login(client))["access_token"])
        assert (await client.post(CONSENT, json=_body("ai_companion_disclosure", True), headers=again)).status_code == 201
        assert (await client.get(CONSENT, headers=again)).status_code == 200
    assert await state.user_service.get_consent_claim(user.user_id) == {"ok": True, "version": "1.0"}


# --- What is gone ---


def test_mvp_100_the_domain_package_exports_the_rule_and_not_the_unused_service() -> None:
    assert {"ConsentStatus", "ConsentPolicySettings", "evaluate_consent_status", "REQUIRED_CONSENTS"} <= set(domain.__all__)
    assert all(hasattr(domain, name) for name in domain.__all__)
    assert not [name for name in ("ConsentService", "ConsentRepository", "ConsentGrantResult", "ConsentRevokeResult",
                                  "ConsentVerificationResult") if hasattr(domain, name)]
