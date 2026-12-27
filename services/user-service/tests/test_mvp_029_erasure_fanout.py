"""MVP-029: deletion publishes user.deleted with the erasure request id, in the same unit of work, and tracks completion."""
from __future__ import annotations

import time
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace
from uuid import UUID, uuid4

import jwt
import pytest
import structlog
from fastapi import FastAPI
from fastapi.testclient import TestClient
from fixtures import (
    InMemoryAccountTokenRepository,
    InMemoryConsentRepository,
    InMemoryErasureRequestRepository,
    InMemoryUserPreferencesRepository,
    InMemoryUserRepository,
)

from solace_events.errors import EventPublishError, NonRetryableEventError
from solace_events.schemas import UserDeletedKafkaEvent, UserErasureCompletedKafkaEvent
from solace_security import middleware as mw
from solace_security.auth import AuthSettings, InMemoryTokenBlacklist, JWTManager
from src.api import router as api_router
from src.domain import service as service_module
from src.domain.entities import User, UserPreferences
from src.domain.erasure import EXPECTED_ERASURE_SERVICES, build_user_data_erasure
from src.domain.service import UserService
from src.domain.value_objects import AccountStatus, ConsentType, UserRole
from src.events import UserCreatedEvent, to_kafka_event
from src.infrastructure.repository import EntityNotFoundError, RepositoryError


class _Plane:
    def __init__(self, fail: bool = False) -> None:
        self.published, self.fail = [], fail

    async def publish(self, event, *, conn=None):
        if self.fail:
            raise EventPublishError("broker down")
        self.published.append((event, conn))
        return event.metadata.event_id


async def _setup(plane):
    users, requests = InMemoryUserRepository(), InMemoryErasureRequestRepository()
    user = await users.save(User(email="gone@example.com", password_hash="h", display_name="Gone"))
    svc = UserService(user_repository=users, preferences_repository=InMemoryUserPreferencesRepository(),
                      erasure_request_repository=requests, event_plane=plane)
    return svc, users, requests, user


def _completed(uid, req, service):
    return UserErasureCompletedKafkaEvent(user_id=uid, service_name=service, erasure_request_id=req,
                                          stores={"rows": 1}, completed_at=datetime.now(UTC))


@pytest.mark.asyncio
async def test_mvp_029_delete_publishes_user_deleted_inside_the_finalize_transaction() -> None:
    plane = _Plane()
    svc, users, requests, user = await _setup(plane)
    result = await svc.delete_user(user.user_id, reason="user_request")
    assert result.success is True and isinstance(result.erasure_request_id, UUID)
    [(event, conn)] = plane.published
    assert (event.event_type, event.user_id, event.reason) == ("user.deleted", user.user_id, "user_request")
    assert event.metadata.correlation_id == result.erasure_request_id
    assert event.metadata.source_service == "user-service" and conn is requests.last_conn
    status = await svc.get_erasure_status(result.erasure_request_id)
    assert status.status == "fanout" and set(status.services) == set(EXPECTED_ERASURE_SERVICES)


@pytest.mark.asyncio
async def test_mvp_029_publish_failure_rolls_back_the_anonymisation() -> None:
    svc, users, requests, user = await _setup(_Plane(fail=True))
    result = await svc.delete_user(user.user_id, reason="user_request")
    assert (result.success, result.error_code) == (False, "DELETE_FAILED")
    assert (await users.get_by_id(user.user_id)).email == "gone@example.com"


@pytest.mark.asyncio
async def test_mvp_029_every_expected_service_must_report() -> None:
    svc, _, _, user = await _setup(_Plane())
    req = (await svc.delete_user(user.user_id, reason="user_request")).erasure_request_id
    for service in EXPECTED_ERASURE_SERVICES[:-1]:
        await svc.handle_erasure_completed(_completed(user.user_id, req, service))
    await svc.handle_erasure_completed(_completed(user.user_id, req, EXPECTED_ERASURE_SERVICES[0]))
    await svc.handle_erasure_completed(_completed(user.user_id, req, "config-service"))
    assert (await svc.get_erasure_status(req)).status == "fanout"
    await svc.handle_erasure_completed(_completed(user.user_id, req, EXPECTED_ERASURE_SERVICES[-1]))
    done = await svc.get_erasure_status(req)
    assert done.status == "complete" and done.completed_at is not None
    with pytest.raises(NonRetryableEventError):
        await svc.handle_erasure_completed(_completed(user.user_id, uuid4(), "memory-service"))


def test_mvp_029_user_created_event_carries_no_contact_details() -> None:
    event = to_kafka_event(UserCreatedEvent(aggregate_id=uuid4(), email="a@b.test", display_name="Al", role="user",
                                            status="pending_verification", timezone="UTC", locale="en-US"))
    assert (event.email, event.display_name) == ("", "")


# --- Beyond the brief's block: the W3 readiness section and the WS-14.11 and WS-14.15 hand-offs ---


@pytest.fixture
def logs(monkeypatch: pytest.MonkeyPatch):
    with structlog.testing.capture_logs() as captured:
        monkeypatch.setattr(service_module, "logger", structlog.get_logger("test"))
        yield captured


def test_mvp_029_the_expected_services_are_those_that_hold_data_of_a_user() -> None:
    """Seven with PHI stores, and analytics with its dead letters (WS-18.F2)."""
    assert sorted(EXPECTED_ERASURE_SERVICES) == [
        "analytics-service", "diagnosis-service", "memory-service", "notification-service", "orchestrator-service",
        "personality-service", "safety-service", "therapy-service"]


@pytest.mark.asyncio
async def test_mvp_029_event_rows_are_a_store_when_given() -> None:
    """The links to external accounts are none: they end with the account (WS-14.F4)."""
    seen: list[UUID] = []

    async def _erase_events(user_id: UUID) -> int:
        seen.append(user_id)
        return 2

    uid = uuid4()
    erasure = build_user_data_erasure(InMemoryUserRepository(), InMemoryUserPreferencesRepository(),
                                      erase_events=_erase_events)
    assert set(erasure.store_names) == {"user_preferences", "clinician_assignments", "event_tables"}
    report = await erasure.erase(str(uid))
    assert report.deleted["event_tables"] == 2 and seen == [uid]


@pytest.mark.asyncio
async def test_mvp_029_the_service_erases_events_and_oauth_accounts_before_it_publishes() -> None:
    steps: list[str] = []

    class _OAuthAccounts:
        async def delete_for_user(self, user_id: UUID, *, conn=None) -> int:
            steps.append("oauth")
            return 1

    async def _erase_events(user_id: UUID) -> int:
        steps.append("events")
        return 3

    class _RecordingPlane(_Plane):
        async def publish(self, event, *, conn=None):
            steps.append("publish")
            return await super().publish(event, conn=conn)

    users, requests = InMemoryUserRepository(), InMemoryErasureRequestRepository()
    user = await users.save(User(email="gone@example.com", password_hash="h", display_name="Gone"))
    svc = UserService(user_repository=users, preferences_repository=InMemoryUserPreferencesRepository(),
                      erasure_request_repository=requests, event_plane=_RecordingPlane(),
                      erase_events=_erase_events, oauth_account_repository=_OAuthAccounts())
    result = await svc.delete_user(user.user_id, reason="user_request")
    assert result.success is True and sorted(steps[:2]) == ["events", "oauth"] and steps[2:] == ["publish"]
    assert requests.local_stores[result.erasure_request_id] == {
        "user_preferences": 0, "clinician_assignments": 0, "event_tables": 3, "oauth_accounts": 1}


@pytest.mark.asyncio
@pytest.mark.parametrize("missing", ["plane", "repository"])
async def test_mvp_029_strict_without_the_fanout_refuses_and_erases_nothing(missing, logs) -> None:
    users, prefs = InMemoryUserRepository(), InMemoryUserPreferencesRepository()
    user = await users.save(User(email="gone@example.com", password_hash="h", display_name="Gone"))
    await prefs.save(UserPreferences(user_id=user.user_id))
    svc = UserService(user_repository=users, preferences_repository=prefs, strict=True,
                      erasure_request_repository=None if missing == "repository" else InMemoryErasureRequestRepository(),
                      event_plane=None if missing == "plane" else _Plane())
    result = await svc.delete_user(user.user_id, reason="user_request")
    assert (result.success, result.error_code, result.erasure_request_id) == (False, "DELETE_FAILED", None)
    assert (await users.get_by_id(user.user_id)).email == "gone@example.com"
    assert await prefs.get_by_user_id(user.user_id) is not None
    assert [e["log_level"] for e in logs if e["event"] == "erasure_fanout_unavailable"] == ["error"]


@pytest.mark.asyncio
async def test_mvp_029_dev_without_the_fanout_still_erases_locally_and_warns(logs) -> None:
    users = InMemoryUserRepository()
    user = await users.save(User(email="gone@example.com", password_hash="h", display_name="Gone"))
    svc = UserService(user_repository=users, preferences_repository=InMemoryUserPreferencesRepository())
    result = await svc.delete_user(user.user_id, reason="user_request")
    assert (result.success, result.erasure_request_id) == (True, None)
    assert await users.get_by_id(user.user_id) is None
    assert [e["log_level"] for e in logs if e["event"] == "erasure_fanout_unavailable"] == ["warning"]
    assert await svc.get_erasure_status(uuid4()) is None


@pytest.mark.asyncio
@pytest.mark.parametrize(("given", "code"), [
    ("I am leaving because of hunter2", "user_request"), (None, "user_request"),
    ("user_request", "user_request"), ("admin_request", "admin_request"),
])
async def test_mvp_029_only_a_reason_code_is_stored_published_and_logged(given, code, logs) -> None:
    plane = _Plane()
    svc, _, requests, user = await _setup(plane)
    result = await svc.delete_user(user.user_id, reason=given)
    assert [event.reason for event, _ in plane.published] == [code]
    assert requests.reasons == {result.erasure_request_id: code}
    assert {e["reason"] for e in logs if "reason" in e} == {code}
    assert "hunter2" not in repr(logs)


@pytest.mark.asyncio
async def test_mvp_029_an_account_that_vanished_during_the_erasure_publishes_nothing() -> None:
    plane = _Plane()
    svc, users, requests, user = await _setup(plane)

    class _LosesTheRow(InMemoryUserPreferencesRepository):
        async def delete(self, user_id) -> bool:
            await users.delete(user_id)
            return False

    svc._prefs_repo = _LosesTheRow()
    result = await svc.delete_user(user.user_id, reason="user_request")
    assert (result.success, result.error_code, result.erasure_request_id) == (False, "USER_NOT_FOUND", None)
    assert plane.published == [] and requests.reasons == {}


@pytest.mark.asyncio
async def test_mvp_029_a_retry_after_a_failed_publish_makes_one_request() -> None:
    plane = _Plane(fail=True)
    svc, users, requests, user = await _setup(plane)
    assert (await svc.delete_user(user.user_id)).success is False
    assert requests.reasons == {}
    plane.fail = False
    result = await svc.delete_user(user.user_id)
    assert result.success is True and list(requests.reasons) == [result.erasure_request_id]
    assert (await svc.delete_user(user.user_id)).error_code == "USER_NOT_FOUND"
    assert len(plane.published) == 1


@pytest.mark.asyncio
async def test_mvp_029_the_tracker_ignores_every_other_event_type() -> None:
    svc, _, _, user = await _setup(_Plane())
    await svc.handle_erasure_completed(UserDeletedKafkaEvent(user_id=user.user_id))


@pytest.mark.asyncio
async def test_mvp_029_a_completion_that_names_another_user_is_refused() -> None:
    """The service erased somebody else's data; counting it would attest an erasure that did not happen."""
    svc, _, _, user = await _setup(_Plane())
    req = (await svc.delete_user(user.user_id)).erasure_request_id
    with pytest.raises(NonRetryableEventError):
        await svc.handle_erasure_completed(_completed(uuid4(), req, "memory-service"))
    assert (await svc.get_erasure_status(req)).services["memory-service"] is None


@pytest.mark.asyncio
async def test_mvp_029_an_unexpected_service_is_logged_and_not_stored(logs) -> None:
    svc, _, _, user = await _setup(_Plane())
    req = (await svc.delete_user(user.user_id)).erasure_request_id
    await svc.handle_erasure_completed(_completed(user.user_id, req, "config-service"))
    assert set((await svc.get_erasure_status(req)).services) == set(EXPECTED_ERASURE_SERVICES)
    (entry,) = (e for e in logs if e["event"] == "erasure_completion_unexpected_service")
    assert (entry["service"], entry["log_level"]) == ("config-service", "warning")


@pytest.mark.asyncio
async def test_mvp_029_the_first_completion_of_a_service_is_kept() -> None:
    svc, _, _, user = await _setup(_Plane())
    req = (await svc.delete_user(user.user_id)).erasure_request_id
    first = _completed(user.user_id, req, "memory-service")
    await svc.handle_erasure_completed(first)
    await svc.handle_erasure_completed(first.model_copy(
        update={"stores": {"rows": 0}, "completed_at": first.completed_at + timedelta(hours=1)}))
    kept = (await svc.get_erasure_status(req)).services["memory-service"]
    assert (kept.stores, kept.completed_at) == ({"rows": 1}, first.completed_at)


@pytest.mark.asyncio
@pytest.mark.parametrize("method", ["get_status", "record_completion"])
async def test_mvp_029_a_database_error_reaches_the_consumer_which_retries(method, monkeypatch) -> None:
    svc, _, requests, user = await _setup(_Plane())
    req = (await svc.delete_user(user.user_id)).erasure_request_id

    async def _down(*args, **kwargs):
        raise RepositoryError("down")

    monkeypatch.setattr(requests, method, _down)
    with pytest.raises(RepositoryError):
        await svc.handle_erasure_completed(_completed(user.user_id, req, "memory-service"))


# --- A write that read the live account and arrives after the erasure ---


@pytest.mark.asyncio
async def test_mvp_029_a_write_overtaken_by_the_erasure_answers_user_not_found() -> None:
    users, uid = InMemoryUserRepository(), None

    class _Overtaken(InMemoryUserPreferencesRepository, InMemoryConsentRepository):
        def __init__(self) -> None:
            InMemoryUserPreferencesRepository.__init__(self)

        async def save(self, record):
            raise EntityNotFoundError("User", record.user_id)

    store = _Overtaken()
    uid = (await users.save(User(email="gone@example.com", password_hash="h", display_name="Gone"))).user_id
    svc = UserService(user_repository=users, preferences_repository=store, consent_repository=store)
    assert (await svc.update_preferences(uid, theme="dark")).error_code == "USER_NOT_FOUND"
    assert (await svc.record_consent(uid, ConsentType.TERMS_OF_SERVICE, True, "1.0")).error_code == "USER_NOT_FOUND"


@pytest.mark.asyncio
async def test_mvp_029_an_assignment_overtaken_by_the_erasure_is_not_found() -> None:
    class _Overtaken(InMemoryUserRepository):
        async def assign_patient_to_clinician(self, clinician_id, patient_id) -> bool:
            return False

    users = _Overtaken()
    patient = await users.save(User(email="p@example.com", password_hash="h", display_name="P"))
    clinician = await users.save(User(email="c@example.com", password_hash="h", display_name="C",
                                      role=UserRole.CLINICIAN, status=AccountStatus.ACTIVE))
    svc = UserService(user_repository=users, preferences_repository=InMemoryUserPreferencesRepository(),
                      account_token_repository=InMemoryAccountTokenRepository())
    result = await svc.assign_patient(clinician.user_id, patient.user_id, requesting_user_id=uuid4(),
                                      requesting_role="admin")
    assert (result.success, result.error_code) == (False, "NOT_FOUND")


# --- GET /api/v1/admin/erasure-requests/{request_id} ---

SECRET = "test-secret-key-32-bytes-long!!!"
URL = "/api/v1/admin/erasure-requests"


def _auth(*roles: str) -> dict[str, str]:
    now = int(time.time())
    token = jwt.encode({"sub": str(uuid4()), "type": "access", "jti": str(uuid4()), "iat": now, "exp": now + 600,
                        "iss": "solace-ai", "aud": "solace-ai-api", "roles": list(roles), "mfa": True,
                        "amr": ["pwd", "otp"]}, SECRET, algorithm="HS256")
    return {"Authorization": f"Bearer {token}"}


def _client(svc: UserService, monkeypatch: pytest.MonkeyPatch) -> TestClient:
    manager = JWTManager(AuthSettings(secret_key=SECRET), token_blacklist=InMemoryTokenBlacklist())
    monkeypatch.setattr(mw, "_get_jwt_manager", lambda: manager)
    app = FastAPI()
    app.include_router(api_router, prefix="/api/v1")
    app.state.service = SimpleNamespace(user_service=svc)
    return TestClient(app)


@pytest.mark.asyncio
async def test_mvp_029_an_admin_reads_the_status_per_service(monkeypatch) -> None:
    svc, _, _, user = await _setup(_Plane())
    req = (await svc.delete_user(user.user_id)).erasure_request_id
    done = _completed(user.user_id, req, "memory-service")
    await svc.handle_erasure_completed(done)
    response = _client(svc, monkeypatch).get(f"{URL}/{req}", headers=_auth("admin"))
    body = response.json()
    assert response.status_code == 200
    assert set(body) == {"request_id", "user_id", "status", "requested_at", "completed_at", "services"}
    assert (body["request_id"], body["user_id"], body["status"], body["completed_at"]) == (
        str(req), str(user.user_id), "fanout", None)
    services = {s.pop("service_name"): s for s in body["services"]}
    assert list(services) == list(EXPECTED_ERASURE_SERVICES)
    memory = services.pop("memory-service")
    assert (memory["status"], memory["stores"]) == ("complete", {"rows": 1})
    assert datetime.fromisoformat(memory["completed_at"]) == done.completed_at
    assert all(s == {"status": "pending", "completed_at": None, "stores": {}} for s in services.values())


@pytest.mark.asyncio
async def test_mvp_029_the_status_is_for_admins_only(monkeypatch) -> None:
    svc, _, _, user = await _setup(_Plane())
    req = (await svc.delete_user(user.user_id)).erasure_request_id
    client = _client(svc, monkeypatch)
    assert client.get(f"{URL}/{req}").status_code == 401
    for role in ("user", "clinician"):
        refused = client.get(f"{URL}/{req}", headers=_auth(role))
        assert refused.status_code == 403 and str(user.user_id) not in refused.text


@pytest.mark.asyncio
async def test_mvp_029_an_unknown_request_is_404_and_a_malformed_id_422(monkeypatch) -> None:
    svc, _, _, _ = await _setup(_Plane())
    client = _client(svc, monkeypatch)
    unknown = client.get(f"{URL}/{uuid4()}", headers=_auth("admin"))
    assert (unknown.status_code, unknown.json()["detail"]["code"]) == (404, "ERASURE_REQUEST_NOT_FOUND")
    assert client.get(f"{URL}/not-a-uuid", headers=_auth("admin")).status_code == 422


@pytest.mark.asyncio
async def test_ws18_f2_a_request_made_before_analytics_was_expected_still_closes(monkeypatch) -> None:
    """The request keeps the list it was made with, so an erasure that is open during the upgrade does not hang."""
    before = tuple(s for s in EXPECTED_ERASURE_SERVICES if s != "analytics-service")
    monkeypatch.setattr(service_module, "EXPECTED_ERASURE_SERVICES", before)
    svc, _, _, user = await _setup(_Plane())
    old = (await svc.delete_user(user.user_id)).erasure_request_id
    monkeypatch.setattr(service_module, "EXPECTED_ERASURE_SERVICES", EXPECTED_ERASURE_SERVICES)
    await svc.handle_erasure_completed(_completed(user.user_id, old, "analytics-service"))  # not waited for
    for name in before:
        assert (await svc.get_erasure_status(old)).status == "fanout"
        await svc.handle_erasure_completed(_completed(user.user_id, old, name))
    status = await svc.get_erasure_status(old)
    assert status.status == "complete" and set(status.services) == set(before)


@pytest.mark.asyncio
async def test_ws18_f2_a_new_request_is_not_complete_without_analytics() -> None:
    svc, _, _, user = await _setup(_Plane())
    req = (await svc.delete_user(user.user_id)).erasure_request_id
    for name in EXPECTED_ERASURE_SERVICES:
        if name != "analytics-service":
            await svc.handle_erasure_completed(_completed(user.user_id, req, name))
    status = await svc.get_erasure_status(req)
    assert (status.status, status.services.get("analytics-service", "absent")) == ("fanout", None)
