"""MVP-035 / MVP-230: the verification email reaches notification-service with a service token and a usable,
expiring, single-use, hashed link."""
from __future__ import annotations

import dataclasses
import hashlib
import json
from datetime import datetime, timedelta, timezone
from urllib.parse import parse_qs, urlsplit
from uuid import UUID

import fakeredis.aioredis
import httpx
import pytest
import structlog
from fastapi import FastAPI

import fixtures
import src.domain.service as service_module
import src.main as main
from runtime_fakes import fake_runtime
from solace_infrastructure.runtime import StartupDependencyError
from solace_infrastructure.runtime.bootstrap import start_service_tokens
from solace_security import service_auth
from src.domain.service import ServiceIntegrationSettings, UserService
from src.domain.value_objects import AccountStatus
from fixtures import InMemoryUserPreferencesRepository, InMemoryUserRepository

REAL_CLIENT = httpx.AsyncClient


def _service() -> UserService:
    svc = UserService(user_repository=InMemoryUserRepository(), preferences_repository=InMemoryUserPreferencesRepository())
    token_repo = getattr(fixtures, "InMemoryAccountTokenRepository", None)  # created by this task; absent on today's tree
    if token_repo is not None:
        svc._account_tokens = token_repo()
    return svc


@pytest.fixture
def outbox(monkeypatch):
    sent: list[httpx.Request] = []
    transport = httpx.MockTransport(lambda request: sent.append(request) or httpx.Response(202, json={}))
    monkeypatch.setattr(service_module.httpx, "AsyncClient", lambda **kw: REAL_CLIENT(transport=transport, **kw))

    async def _headers(target: str, *, on_behalf_of=None) -> dict[str, str]:
        assert target == "notification-service" and on_behalf_of is None
        return {"Authorization": "Bearer svc-token", "X-Request-ID": "req-1"}

    monkeypatch.setattr(service_module, "service_auth_headers", _headers, raising=False)
    monkeypatch.setenv("SERVICE_NOTIFICATION_SERVICE_URL", "http://notification-service:8003")
    monkeypatch.setenv("USER_SERVICE_FRONTEND_URL", "https://app.example.test")
    return sent


@pytest.mark.asyncio
async def test_mvp_035_verification_email_reaches_notification_with_a_service_token(outbox) -> None:
    svc = _service()
    result = await svc.create_user(email="verify@example.com", password_hash="h", display_name="Ver")
    assert result.success is True
    [request] = outbox
    assert str(request.url) == "http://notification-service:8003/api/v1/notifications/email"
    assert request.headers["Authorization"] == "Bearer svc-token"
    body = json.loads(request.content)
    assert (body["to_email"], body["template_type"]) == ("verify@example.com", "email_verification")
    link = body["variables"]["verification_link"]
    query = parse_qs(urlsplit(link).query)
    assert link.startswith("https://app.example.test/verify-email?")
    assert query["user_id"] == [str(result.user.user_id)] and len(query["token"][0]) >= 43


class _Clock:
    def __init__(self) -> None:
        self.now = datetime(2026, 10, 18, 12, 0, tzinfo=timezone.utc)

    def __call__(self) -> datetime:
        return self.now


@pytest.mark.asyncio
async def test_mvp_230_verification_token_is_hashed_single_use_and_expiring(outbox) -> None:
    from fixtures import InMemoryAccountTokenRepository

    clock, users = _Clock(), InMemoryUserRepository()
    tokens = InMemoryAccountTokenRepository(now=clock)
    svc = UserService(user_repository=users, preferences_repository=InMemoryUserPreferencesRepository(),
                      account_token_repository=tokens)
    first = (await svc.create_user(email="one@example.com", password_hash="h", display_name="One")).user
    token = parse_qs(urlsplit(json.loads(outbox[-1].content)["variables"]["verification_link"]).query)["token"][0]
    assert list(tokens.rows()) == [hashlib.sha256(token.encode()).hexdigest()]
    assert (await users.get_by_id(first.user_id)).email_verification_token is None
    assert (await svc.verify_email(UUID(int=0), token)).error_code == "INVALID_TOKEN"  # unknown user, token kept
    assert (await svc.verify_email(None, token)).success is True
    assert (await svc.verify_email(first.user_id, token)).error_code == "ALREADY_VERIFIED"

    second = (await svc.create_user(email="two@example.com", password_hash="h", display_name="Two")).user
    late = parse_qs(urlsplit(json.loads(outbox[-1].content)["variables"]["verification_link"]).query)["token"][0]
    clock.now += timedelta(hours=25)
    assert (await svc.verify_email(second.user_id, late)).error_code == "INVALID_TOKEN"
    assert (await users.get_by_id(second.user_id)).email_verified is False


@pytest.mark.parametrize("env", ["staging", "production"])
def test_mvp_035_strict_rejects_a_localhost_link_base(monkeypatch, env) -> None:
    monkeypatch.setenv("USER_SERVICE_FRONTEND_URL", "http://localhost:3000")
    with pytest.raises(ValueError, match="USER_SERVICE_FRONTEND_URL"):
        ServiceIntegrationSettings().validate_for_environment(env)


# --- Beyond the brief's block: W1 readiness addenda, the token contract and the start-up wiring ---


@pytest.fixture
def logs(monkeypatch):
    """Every log line of the service and of main, whatever an earlier test configured or cached."""
    was_configured, config = structlog.is_configured(), structlog.get_config()
    structlog.reset_defaults()
    for module in (service_module, main):
        monkeypatch.setattr(module, "logger", structlog.get_logger(module.__name__))
    with structlog.testing.capture_logs() as captured:
        yield captured
    if was_configured:
        structlog.configure(**config)


def _wired(**kwargs):
    from fixtures import InMemoryAccountTokenRepository

    users, tokens = InMemoryUserRepository(), InMemoryAccountTokenRepository()
    svc = UserService(user_repository=users, preferences_repository=InMemoryUserPreferencesRepository(),
                      account_token_repository=tokens, **kwargs)
    return svc, users, tokens


async def _signup(svc: UserService, email: str = "person@example.com"):
    return (await svc.create_user(email=email, password_hash="h", display_name="P")).user


@pytest.mark.asyncio
async def test_mvp_230_a_token_of_another_user_is_refused_and_stays_usable(outbox) -> None:
    svc, _, tokens = _wired()
    owner, other = await _signup(svc, "owner@example.com"), await _signup(svc, "other@example.com")
    raw = tokens.issued[0][2]
    assert (await svc.verify_email(other.user_id, raw)).error_code == "INVALID_TOKEN"
    assert (await svc.verify_email(owner.user_id, raw)).success is True


@pytest.mark.asyncio
async def test_mvp_230_a_token_of_another_purpose_does_not_verify_an_email(outbox) -> None:
    svc, _, tokens = _wired()
    user = await _signup(svc)
    setup = await tokens.issue(user.user_id, "account_setup", timedelta(hours=1))
    assert (await svc.verify_email(user.user_id, setup)).error_code == "INVALID_TOKEN"
    assert (await svc.verify_email(None, setup)).error_code == "INVALID_TOKEN"
    assert await tokens.consume(setup, "account_setup") == user.user_id


@pytest.mark.asyncio
async def test_mvp_230_resend_revokes_the_previous_link(outbox) -> None:
    svc, _, tokens = _wired()
    user = await _signup(svc)
    new, error = await svc.resend_verification_email(user.user_id)
    first, second = (raw for _, _, raw in tokens.issued)
    assert (new, error) == (second, None) and first != second
    assert (await svc.verify_email(user.user_id, first)).error_code == "INVALID_TOKEN"
    assert (await svc.verify_email(user.user_id, second)).success is True


@pytest.mark.asyncio
@pytest.mark.parametrize("status", [AccountStatus.SUSPENDED, AccountStatus.INACTIVE])
async def test_mvp_230_a_link_never_reactivates_a_stopped_account(outbox, status) -> None:
    svc, users, tokens = _wired()
    user = await _signup(svc)
    user.status = status
    await users.overwrite(user)
    assert (await svc.verify_email(user.user_id, tokens.issued[-1][2])).success is True
    stored = await users.get_by_id(user.user_id)
    assert (stored.email_verified, stored.status) == (True, status)


@pytest.mark.asyncio
@pytest.mark.parametrize("with_user_id", [True, False])
async def test_mvp_230_a_deleted_users_token_is_invalid(outbox, with_user_id) -> None:
    svc, users, tokens = _wired()
    user = await _signup(svc)
    user.soft_delete()
    await users.overwrite(user)
    result = await svc.verify_email(user.user_id if with_user_id else None, tokens.issued[-1][2])
    assert (result.success, result.error_code) == (False, "INVALID_TOKEN")


@pytest.mark.asyncio
async def test_mvp_230_a_token_store_failure_after_commit_does_not_fail_the_signup(outbox, logs) -> None:
    """The account is committed first: CREATE_FAILED here would lock the user out with EMAIL_EXISTS."""
    svc, users, tokens = _wired()

    async def _down(*args, **kwargs):
        raise RuntimeError("token store down password=hunter2")

    tokens.issue = _down
    result = await svc.create_user(email="late@example.com", password_hash="h", display_name="L")
    assert result.success is True and await users.get_by_email("late@example.com") is not None
    assert outbox == []
    assert "initial_verification_email_failed" in [entry["event"] for entry in logs]
    assert "hunter2" not in repr(logs)


@pytest.mark.asyncio
async def test_mvp_230_without_a_token_store_nothing_is_issued_or_sent(outbox, logs) -> None:
    svc = UserService(user_repository=InMemoryUserRepository(), preferences_repository=InMemoryUserPreferencesRepository())
    user = await _signup(svc)
    assert await svc.resend_verification_email(user.user_id) == (None, "Verification email could not be sent")
    assert (await svc.verify_email(user.user_id, "anything")).error_code == "INVALID_TOKEN"
    assert (await svc.verify_email(None, "anything")).error_code == "INVALID_TOKEN"
    assert outbox == [] and user.email_verification_token is None
    unavailable = [entry["log_level"] for entry in logs if entry["event"] == "verification_tokens_unavailable"]
    assert unavailable == ["warning"] * 4


@pytest.mark.asyncio
async def test_mvp_035_logs_carry_no_token_link_or_address(outbox, logs) -> None:
    svc, _, tokens = _wired()
    user = await _signup(svc, "phi-log@example.com")
    raw = tokens.issued[-1][2]
    assert (await svc.verify_email(user.user_id, raw)).success is True
    assert "verification_email_sent" in [entry["event"] for entry in logs]
    for secret in (raw, hashlib.sha256(raw.encode()).hexdigest(), "verify-email?", "phi-log@example.com"):
        assert secret not in repr(logs)


@pytest.mark.asyncio
async def test_mvp_035_no_service_token_means_no_request(outbox, monkeypatch) -> None:
    """Without service auth the send fails closed: no unauthenticated request leaves the process."""
    async def _uninitialised(target, *, on_behalf_of=None):
        raise RuntimeError("service auth is not initialized")

    monkeypatch.setattr(service_module, "service_auth_headers", _uninitialised, raising=False)
    svc, _, _ = _wired()
    assert await _signup(svc) is not None
    assert outbox == []


@pytest.mark.asyncio
async def test_mvp_035_the_injected_client_factory_sends_the_email(outbox) -> None:
    mine: list[httpx.Request] = []
    transport = httpx.MockTransport(lambda request: mine.append(request) or httpx.Response(202, json={}))
    svc, _, _ = _wired(http_client_factory=lambda: REAL_CLIENT(transport=transport))
    await _signup(svc)
    assert len(mine) == 1 and outbox == []


def test_mvp_035_settings_read_the_platform_variables(monkeypatch) -> None:
    for name in ("SERVICE_NOTIFICATION_SERVICE_URL", "USER_SERVICE_NOTIFICATION_SERVICE_URL", "USER_SERVICE_FRONTEND_URL"):
        monkeypatch.delenv(name, raising=False)
    settings = ServiceIntegrationSettings()
    assert (settings.notification_service_url, settings.frontend_url) == (
        "http://notification-service:8003", "http://localhost:3000")
    monkeypatch.setenv("USER_SERVICE_NOTIFICATION_SERVICE_URL", "http://legacy.test")
    monkeypatch.setenv("SERVICE_NOTIFICATION_SERVICE_URL", "http://platform.test")
    assert ServiceIntegrationSettings().notification_service_url == "http://platform.test"
    assert ServiceIntegrationSettings(notification_service_url="http://kw.test").notification_service_url == "http://kw.test"


@pytest.mark.parametrize("url", ["", "http://127.0.0.1:3000", "http://127.9.9.9", "http://[::1]:3000", "http://0.0.0.0",
                                 "https://LOCALHOST", "https://localhost.", "https://app.localhost", "app.example.test",
                                 "http://[broken"])
def test_mvp_035_strict_rejects_every_unusable_link_host(monkeypatch, url) -> None:
    monkeypatch.setenv("USER_SERVICE_FRONTEND_URL", url)
    with pytest.raises(ValueError, match="USER_SERVICE_FRONTEND_URL") as refused:
        ServiceIntegrationSettings().validate_for_environment("production")
    assert not url or url not in str(refused.value)


@pytest.mark.parametrize("env", ["staging", "production"])
@pytest.mark.parametrize("url", ["http://app.example.test", "HTTP://app.example.test", "http://203.0.113.7",
                                 "ftp://app.example.test", "//app.example.test", "http://invalid.example.test",
                                 "http://app.notinvalid", "http://e2e.invalid@app.example.test", "ftp://app.e2e.invalid"])
def test_mvp_035_strict_refuses_a_link_base_without_https(monkeypatch, env, url) -> None:
    """The link carries a one-time token that sets a password or verifies an account: never in clear text."""
    monkeypatch.setenv("USER_SERVICE_FRONTEND_URL", url)
    with pytest.raises(ValueError, match="USER_SERVICE_FRONTEND_URL.*https") as refused:
        ServiceIntegrationSettings().validate_for_environment(env)
    assert url not in str(refused.value)


@pytest.mark.parametrize("url", ["https://app.example.test", "HTTPS://app.example.test:8443/base",
                                 "http://app.e2e.invalid", "http://app.e2e.INVALID.", "https://app.e2e.invalid"])
def test_mvp_035_strict_accepts_https_and_the_unroutable_invalid_hosts(monkeypatch, url) -> None:
    """The strict E2E profile links to http://app.e2e.invalid; RFC 2606 keeps ``.invalid`` off every network."""
    monkeypatch.setenv("USER_SERVICE_FRONTEND_URL", url)
    ServiceIntegrationSettings().validate_for_environment("production")


def test_mvp_035_development_still_links_over_http(monkeypatch) -> None:
    monkeypatch.setenv("USER_SERVICE_FRONTEND_URL", "http://app.example.test")
    ServiceIntegrationSettings().validate_for_environment("development")


def test_mvp_035_link_guard_follows_the_bare_environment_too(monkeypatch) -> None:
    monkeypatch.setenv("USER_SERVICE_FRONTEND_URL", "http://localhost:3000")
    ServiceIntegrationSettings().validate_for_environment("development")
    monkeypatch.setenv("ENVIRONMENT", "staging")
    with pytest.raises(ValueError, match="USER_SERVICE_FRONTEND_URL"):
        ServiceIntegrationSettings().validate_for_environment("development")
    monkeypatch.setenv("USER_SERVICE_FRONTEND_URL", "https://app.example.test")
    ServiceIntegrationSettings().validate_for_environment("production")


async def _boot(runtime):
    """The two start-up steps of the lifespan: the runtime mints a service token, then the service is composed."""
    runtime.service_tokens = start_service_tokens(main.SPEC, runtime)
    return await main.build_user_service_state(runtime, FastAPI())


@pytest.fixture
def strict_boot(monkeypatch):
    """A strict composition whose Redis, Postgres pool, link base and signing key are all good."""
    monkeypatch.setattr(service_auth, "_service_token_manager", None)
    monkeypatch.setattr(main, "SPEC", dataclasses.replace(main.SPEC, environment="production"))
    monkeypatch.setenv("USER_SERVICE_FRONTEND_URL", "https://app.example.test")
    monkeypatch.setenv("AUTH_SECRET_KEY", "synthetic-signing-key-for-tests-0123456789")
    return lambda: _boot(
        fake_runtime(redis=fakeredis.aioredis.FakeRedis(decode_responses=True), pg_pool=object(),
                     environment="production"))


@pytest.mark.asyncio
async def test_mvp_035_startup_wires_tokens_and_service_auth(strict_boot) -> None:
    state = await strict_boot()
    assert type(state.user_service._account_tokens).__name__ == "PostgresAccountTokenRepository"
    headers = await service_auth.service_auth_headers("notification-service")
    checked = service_auth.get_service_token_manager().validate_service_token(
        headers["Authorization"].removeprefix("Bearer "), ["service:write:notification"])
    assert (checked.authenticated, checked.service_name) == (True, "user-service")


@pytest.mark.asyncio
async def test_mvp_035_the_service_keeps_the_token_manager_of_the_runtime(monkeypatch) -> None:
    """WS-04.6: a second ``initialize_service_auth`` would leave ``runtime.service_tokens`` unused by the senders."""
    monkeypatch.setattr(service_auth, "_service_token_manager", None)
    monkeypatch.setenv("AUTH_SECRET_KEY", "synthetic-signing-key-for-tests-0123456789")
    runtime = fake_runtime(redis=None, environment="development")
    await _boot(runtime)
    assert service_auth.get_service_token_manager() is runtime.service_tokens


@pytest.mark.asyncio
async def test_mvp_035_strict_startup_refuses_a_localhost_link_base(strict_boot, monkeypatch) -> None:
    monkeypatch.setenv("USER_SERVICE_FRONTEND_URL", "http://localhost:3000")
    with pytest.raises(StartupDependencyError, match="USER_SERVICE_FRONTEND_URL"):
        await strict_boot()


@pytest.mark.asyncio
@pytest.mark.parametrize("key", [None, "too-short"])
async def test_mvp_035_strict_startup_refuses_without_a_service_token(strict_boot, monkeypatch, key) -> None:
    monkeypatch.delenv("AUTH_SECRET_KEY")
    if key is not None:
        monkeypatch.setenv("AUTH_SECRET_KEY", key)
    with pytest.raises(StartupDependencyError, match="AUTH_SECRET_KEY") as refused:
        await strict_boot()
    assert "too-short" not in str(refused.value) and refused.value.__cause__ is None
    assert refused.value.__suppress_context__ is True


@pytest.mark.asyncio
async def test_mvp_035_dev_boots_without_a_signing_key_and_warns(monkeypatch, logs) -> None:
    monkeypatch.setattr(service_auth, "_service_token_manager", None)
    monkeypatch.delenv("AUTH_SECRET_KEY", raising=False)
    state = await _boot(fake_runtime(redis=None, environment="development"))
    assert state.initialized is True
    assert [entry["log_level"] for entry in logs if entry["event"] == "service_auth_unavailable"] == ["warning"]
