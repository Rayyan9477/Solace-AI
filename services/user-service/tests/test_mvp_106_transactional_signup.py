"""MVP-106 / MVP-327: a failed signup leaves no account; results and logs never carry exception text or email."""
from __future__ import annotations

from contextlib import asynccontextmanager
from types import SimpleNamespace
from uuid import uuid4

import fixtures
import httpx
import pytest
import structlog
from fastapi import FastAPI
from fastapi.testclient import TestClient
from fixtures import InMemoryAccountTokenRepository, InMemoryUserPreferencesRepository, InMemoryUserRepository

import src.domain.entities as entities
import src.domain.service as service_module
import src.infrastructure.postgres_repository as pg_repo
from solace_common.request_context import get_current_user_id
from solace_infrastructure.database.connection_manager import ConnectionPoolManager
from solace_security import middleware as security_middleware
from src.api import router
from src.api_deps import get_current_user, get_session_revoker, get_user_service
from src.domain.entities import User, UserPreferences
from src.domain.service import ConsentResult, UpdatePreferencesResult, UpdateUserResult, UserService
from src.domain.value_objects import ConsentType
from src.infrastructure.password_service import PasswordConfig, PasswordService

SECRET_TEXT = "db-internal:5432 password=hunter2"
FIXED = {"update_user": "Profile update failed", "change_password": "Password change failed",
         "delete_user": "Account deletion failed", "update_preferences": "Preferences update failed",
         "record_consent": "Consent could not be recorded", "set_on_call_status": "On-call update failed",
         "verify_email": "Email verification failed"}


@pytest.fixture(autouse=True)
def _logs_at_debug(monkeypatch):
    """Earlier tests in the suite boot the runtime, which filters DEBUG and caches loggers; a capture would then
    miss lines and the "no email in the logs" checks would pass on nothing. Every line is visible here."""
    was_configured, config = structlog.is_configured(), structlog.get_config()
    structlog.reset_defaults()
    for module in (service_module, pg_repo, entities, fixtures):
        monkeypatch.setattr(module, "logger", structlog.get_logger(module.__name__))
    yield
    if was_configured:
        structlog.configure(**config)


class _BrokenPrefs(InMemoryUserPreferencesRepository):
    async def save(self, preferences):
        raise RuntimeError('null value in column "id" of relation "user_preferences" violates not-null constraint')


class _Exploding:
    def __getattr__(self, name):
        async def _boom(*args, **kwargs):
            raise RuntimeError(f"connection to {SECRET_TEXT} failed")
        return _boom


@pytest.mark.asyncio
async def test_mvp_106_failed_preferences_leave_no_account_and_retry_succeeds() -> None:
    users = InMemoryUserRepository()
    failed = await UserService(user_repository=users, preferences_repository=_BrokenPrefs()).create_user(
        email="tx@example.com", password_hash="h", display_name="Tx")
    assert (failed.success, failed.error_code, failed.error) == (False, "CREATE_FAILED", "Registration failed")
    assert await users.get_by_email("tx@example.com") is None
    retry = await UserService(user_repository=users, preferences_repository=InMemoryUserPreferencesRepository()
                              ).create_user(email="tx@example.com", password_hash="h", display_name="Tx")
    assert retry.success is True


@pytest.mark.asyncio
@pytest.mark.parametrize("op", sorted(FIXED))
async def test_mvp_327_service_errors_never_echo_exception_text(op) -> None:
    svc = UserService(user_repository=_Exploding(), preferences_repository=_Exploding(),
                      consent_repository=_Exploding(), password_service=PasswordService(PasswordConfig()))
    uid = uuid4()
    calls = {"update_user": lambda: svc.update_user(uid, display_name="X"),
             "change_password": lambda: svc.change_password(uid, "Old1pass", "hash"),
             "delete_user": lambda: svc.delete_user(uid, reason="user_request"),
             "update_preferences": lambda: svc.update_preferences(uid, theme="dark"),
             "record_consent": lambda: svc.record_consent(uid, ConsentType.TERMS_OF_SERVICE, True, "1.0"),
             "set_on_call_status": lambda: svc.set_on_call_status(uid, True),
             "verify_email": lambda: svc.verify_email(uid, "token")}
    with structlog.testing.capture_logs() as logs:
        result = await calls[op]()
    assert result.success is False and result.error == FIXED[op]
    assert not [entry for entry in logs if "hunter2" in repr(entry) or "db-internal" in repr(entry)]


@pytest.mark.asyncio
async def test_mvp_327_signup_logs_carry_no_email_address() -> None:
    svc = UserService(user_repository=InMemoryUserRepository(), preferences_repository=InMemoryUserPreferencesRepository())
    with structlog.testing.capture_logs() as logs:
        await svc.create_user(email="phi-log@example.com", password_hash="h", display_name="Phi")
    assert not [entry for entry in logs if "phi-log@example.com" in repr(entry)]


# --- Beyond the brief's block: W1 readiness addenda and the two WS-14.1 hand-offs (SPE-1, SPE-2) ---


class _RecordingPrefs(InMemoryUserPreferencesRepository):
    """Records the RLS user (``app.current_user_id``) that each repository call would run as."""

    def __init__(self) -> None:
        super().__init__()
        self.contexts: list[tuple[str, str | None]] = []

    async def get_by_user_id(self, user_id):
        self.contexts.append(("get", get_current_user_id()))
        return await super().get_by_user_id(user_id)

    async def save(self, preferences):
        self.contexts.append(("save", get_current_user_id()))
        return await super().save(preferences)

    async def update(self, user_id, changes):
        self.contexts.append(("update", get_current_user_id()))
        return await super().update(user_id, changes)


@pytest.mark.asyncio
async def test_mvp_327_update_preferences_reads_and_writes_as_the_owner() -> None:
    """SPE-1: the existence check, the default create and the update all run under the owner's RLS context."""
    prefs, users = _RecordingPrefs(), InMemoryUserRepository()
    owner = (await users.save(User(email="owner@example.com", password_hash="h", display_name="Owner"))).user_id
    svc = UserService(user_repository=users, preferences_repository=prefs)
    assert (await svc.update_preferences(owner, theme="dark")).success is True
    assert (await svc.update_preferences(owner, theme="light")).success is True
    assert prefs.contexts == [(call, str(owner)) for call in ("get", "save", "update", "get", "update")]
    assert get_current_user_id() is None


@pytest.mark.asyncio
async def test_mvp_106_lost_signup_race_is_email_exists() -> None:
    """The unique index, not the pre-check, decides a race; the loser learns only the fixed message."""
    users = InMemoryUserRepository()
    svc = UserService(user_repository=users, preferences_repository=InMemoryUserPreferencesRepository())
    assert (await svc.create_user(email="race@example.com", password_hash="h", display_name="A")).success is True

    async def _not_yet_visible(email):
        return None

    users.get_by_email = _not_yet_visible
    with structlog.testing.capture_logs() as logs:
        lost = await svc.create_user(email="race@example.com", password_hash="h", display_name="B")
    assert (lost.success, lost.error_code, lost.error) == (False, "EMAIL_EXISTS", "Email already registered")
    assert await users.count() == 1
    assert "race@example.com" not in repr(logs)


@pytest.mark.asyncio
async def test_mvp_106_event_failure_after_commit_does_not_report_a_failed_signup() -> None:
    """The account is committed before the event: CREATE_FAILED here would lock the user out with EMAIL_EXISTS."""
    users = InMemoryUserRepository()
    svc = UserService(user_repository=users, preferences_repository=InMemoryUserPreferencesRepository(),
                      event_publisher=_Exploding())
    with structlog.testing.capture_logs() as logs:
        result = await svc.create_user(email="evt@example.com", password_hash="h", display_name="E")
    assert result.success is True
    assert await users.get_by_email("evt@example.com") is not None
    assert [entry["error_type"] for entry in logs if entry["event"] == "user_created_event_failed"] == ["RuntimeError"]
    assert "hunter2" not in repr(logs)


@pytest.mark.asyncio
@pytest.mark.parametrize(("op", "updates", "message"), [
    ("update_user", {"locale": SECRET_TEXT}, "Profile update failed"),
    ("update_preferences", {"theme": SECRET_TEXT}, "Preferences update failed"),
])
async def test_mvp_327_validation_errors_never_echo_the_rejected_value(op, updates, message) -> None:
    """A pydantic ValidationError is a ValueError whose text quotes the input (a bio can hold PHI)."""
    svc = UserService(user_repository=InMemoryUserRepository(), preferences_repository=InMemoryUserPreferencesRepository())
    user = (await svc.create_user(email="val@example.com", password_hash="h", display_name="V")).user
    with structlog.testing.capture_logs() as logs:
        result = await getattr(svc, op)(user.user_id, **updates)
    assert (result.success, result.error_code, result.error) == (False, "VALIDATION_ERROR", message)
    assert "hunter2" not in repr(logs)


@pytest.mark.asyncio
async def test_mvp_327_other_service_paths_never_echo_exception_text(monkeypatch) -> None:
    svc = UserService(user_repository=_Exploding(), preferences_repository=_Exploding())
    monkeypatch.setattr("src.domain.service.httpx.AsyncClient", _exploding_client)
    with structlog.testing.capture_logs() as logs:
        assert await svc.resend_verification_email(uuid4()) == (None, "Verification email could not be sent")
        await svc.record_login_attempt(uuid4(), success=False)
        assert await svc.get_on_call_clinicians() == []
    failures = {entry["event"]: entry["error_type"] for entry in logs if "error_type" in entry}
    assert failures == dict.fromkeys(("verification_resend_failed", "login_attempt_record_failed",
                                      "get_on_call_clinicians_failed"), "RuntimeError")
    assert not [entry for entry in logs if "hunter2" in repr(entry) or "db-internal" in repr(entry)]


def _exploding_client(**kwargs):
    raise RuntimeError(f"connection to {SECRET_TEXT} failed")


@pytest.mark.asyncio
@pytest.mark.parametrize("outcome", ["sent", "http_error", "timeout", "error"])
async def test_mvp_327_verification_email_logs_carry_no_address_or_token(monkeypatch, outcome) -> None:
    def _respond(request: httpx.Request) -> httpx.Response:
        if outcome == "timeout":
            raise httpx.ReadTimeout("slow phi-log@example.com")
        if outcome == "error":
            raise httpx.ConnectError("refused phi-log@example.com")
        return httpx.Response(202 if outcome == "sent" else 503)

    real_client = httpx.AsyncClient
    monkeypatch.setattr("src.domain.service.httpx.AsyncClient",
                        lambda **kw: real_client(transport=httpx.MockTransport(_respond), **kw))

    async def _headers(target_service, *, on_behalf_of=None):
        return {"Authorization": "Bearer svc-token"}

    monkeypatch.setattr(service_module, "service_auth_headers", _headers)
    svc = UserService(user_repository=InMemoryUserRepository(), preferences_repository=InMemoryUserPreferencesRepository(),
                      account_token_repository=InMemoryAccountTokenRepository())
    with structlog.testing.capture_logs() as logs:
        user = (await svc.create_user(email="phi-log@example.com", password_hash="h", display_name="Phi")).user
        token, error = await svc.resend_verification_email(user.user_id)
    assert token and error is None
    assert ("verification_email_sent" in repr(logs)) is (outcome == "sent")
    assert "phi-log@example.com" not in repr(logs) and token not in repr(logs)


@pytest.mark.asyncio
async def test_mvp_327_postgres_repository_logs_carry_no_email(monkeypatch) -> None:
    """SPE-2: ``user_saved_postgres`` named the address."""
    class _Conn:
        async def fetchrow(self, query, *args):
            return {}

    @asynccontextmanager
    async def _connection(pool_name="default", *args, **kwargs):
        yield _Conn()

    monkeypatch.setattr(ConnectionPoolManager, "acquire", _connection)
    monkeypatch.setattr(ConnectionPoolManager, "transaction", _connection)
    repo, prefs = pg_repo.PostgresUserRepository(), pg_repo.PostgresUserPreferencesRepository()
    user = User(email="phi-log@example.com", password_hash="h", display_name="Phi")
    with structlog.testing.capture_logs() as logs:
        await repo.save(user)
        await repo.save_with_preferences(user, UserPreferences(user_id=user.user_id), preferences_repository=prefs)
    assert [entry["event"] for entry in logs].count("user_saved_postgres") == 2
    assert "phi-log@example.com" not in repr(logs)


@pytest.mark.parametrize(("method", "path", "body", "op", "result", "expected"), [
    ("PUT", "/users/me", {"bio": "x"}, "update_user", UpdateUserResult,
     {"USER_NOT_FOUND": (404, "User not found"), "VALIDATION_ERROR": (400, "Profile update failed"),
      "UPDATE_FAILED": (400, "Profile update failed")}),
    ("PUT", "/users/me/preferences", {"theme": "dark"}, "update_preferences", UpdatePreferencesResult,
     {"VALIDATION_ERROR": (400, "Preferences update failed"), "UPDATE_FAILED": (400, "Preferences update failed")}),
    ("POST", "/users/me/consent", {"consent_type": "terms_of_service", "granted": True}, "record_consent", ConsentResult,
     {"SERVICE_UNAVAILABLE": (400, "Consent could not be recorded"),
      "RECORD_FAILED": (400, "Consent could not be recorded")}),
    ("PUT", "/users/{me}/on-call", {"is_on_call": True}, "set_on_call_status", UpdateUserResult,
     {"USER_NOT_FOUND": (404, "User not found"), "INVALID_ROLE": (400, "Only clinicians can be set on-call"),
      "UPDATE_FAILED": (500, "On-call update failed")}),
])
def test_mvp_327_routes_answer_with_a_code_and_a_fixed_message(method, path, body, op, result, expected) -> None:
    """The route's text is its own: even a result that carried exception text would not reach the client."""
    uid = uuid4()

    class _Service:
        code = ""

        def __getattr__(self, name):
            assert name == op

            async def _fail(*args, **kwargs):
                return result(error=f"connection to {SECRET_TEXT} failed", error_code=self.code)
            return _fail

    app, svc = FastAPI(), _Service()
    app.include_router(router)
    app.dependency_overrides[get_current_user] = lambda: SimpleNamespace(user_id=uid, role="clinician")
    app.dependency_overrides[get_user_service] = lambda: svc
    app.dependency_overrides[get_session_revoker] = lambda: None  # a failed change ends no session (WS-14.17)
    app.dependency_overrides[security_middleware.get_current_user] = lambda: security_middleware.AuthenticatedUser(
        user_id=str(uid), token_type="access", roles=["admin"], mfa=True)  # the on-call route is admin-only (WS-14.8)
    with TestClient(app) as client:
        for code, (status, message) in expected.items():
            svc.code = code
            response = client.request(method, path.format(me=uid), json=body)
            assert response.status_code == status
            assert response.json() == {"detail": {"code": code, "message": message}}
