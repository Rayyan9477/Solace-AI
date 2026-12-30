"""MVP-099: a locked-out or forgetful user can recover the account by email, safely."""
from __future__ import annotations

import asyncio
import json
import re
import ssl
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from typing import Any
from urllib.parse import parse_qs, urlsplit
from uuid import uuid4

import httpx
import pytest
from fastapi import FastAPI
from fixtures import InMemoryAccountTokenRepository, InMemoryErasureRequestRepository
from identity_testkit import (
    PASSWORD,
    bearer,
    build_identity_app,
    build_identity_state,
    client_for,
    enable_google_oauth,
    google_round_trip,
    install_audit_spy,
    login,
    seed_totp,
    seed_user,
)
from runtime_fakes import fake_runtime, strict_token_env
from structlog.testing import capture_logs

import src.domain.service as domain_service
import src.password_reset as password_reset
from solace_infrastructure.runtime import StartupDependencyError
from solace_security.audit import AuditEventType as E
from solace_security.audit import AuditOutcome as O
from src import api_auth, identity_wiring, main
from src.api import router as users_router
from src.config import UserServiceSettings
from src.domain.entities import User
from src.domain.service import ServiceIntegrationSettings, UserService
from src.domain.value_objects import AccountStatus, UserRole
from src.infrastructure.oauth_google import GoogleIdentity
from src.infrastructure.repository import RepositoryError
from src.main import ServiceState
from src.password_reset import (
    InMemoryPasswordResetTokenStore,
    PasswordResetMailer,
    PasswordResetService,
    PostgresPasswordResetTokenStore,
)

FORGOT = "/api/v1/auth/password/forgot"
RESET = "/api/v1/auth/password/reset"
LOGIN = "/api/v1/auth/login"
SETUP = "/api/v1/users/account-setup"
NEW = "Brand-New-Horse-3"
ALICE = "alice@example.com"


@pytest.fixture(autouse=True)
def _fresh_budgets():
    api_auth._reset_resend_throttle()
    yield
    api_auth._reset_resend_throttle()


def _mailbox(state) -> list:
    return state.reset_mailer.sent  # RecordingResetMailer from the test kit: (email, raw token, expiry_minutes)


def _error(response: httpx.Response) -> tuple[int, str]:
    return response.status_code, response.json()["error"]["code"]


async def _down(*args: Any, **kwargs: Any) -> Any:
    raise ConnectionError("synthetic-secret")


async def _link(client: httpx.AsyncClient, state, email: str = ALICE) -> str:
    """Ask for a reset and return the raw token of the mail."""
    assert (await client.post(FORGOT, json={"email": email})).status_code == 202
    assert _mailbox(state)[-1][0] == email
    return _mailbox(state)[-1][1]


async def _reset(client: httpx.AsyncClient, token: str, password: str = NEW) -> httpx.Response:
    return await client.post(RESET, json={"token": token, "new_password": password})


async def _set(state, user, **columns: Any) -> None:
    current = await state.user_repository.get_by_id(user.user_id)
    await state.user_repository.overwrite(current.model_copy(update=columns))


# --- The brief's cases ---


async def test_mvp_099_forgot_answers_the_same_for_known_and_unknown_addresses():
    app, state = build_identity_app()
    await seed_user(state)
    sent = _mailbox(state)
    async with client_for(app) as c:
        known = await c.post(FORGOT, json={"email": "alice@example.com"})
        unknown = await c.post(FORGOT, json={"email": "ghost@example.com"})
    assert (known.status_code, unknown.status_code) == (202, 202) and known.json() == unknown.json()
    assert known.json() == {"status": "accepted"}
    assert [(e, m) for e, _t, m in sent] == [("alice@example.com", 30)]


async def test_mvp_099_reset_sets_the_password_and_revokes_every_session():
    app, state = build_identity_app()
    await seed_user(state)
    sent = _mailbox(state)
    async with client_for(app) as c:
        old = await login(c)
        await c.post(FORGOT, json={"email": "alice@example.com"})
        r = await c.post(RESET, json={"token": sent[0][1], "new_password": NEW})
        assert r.status_code == 200 and r.json() == {"status": "password_reset"}
        assert (await c.post("/api/v1/auth/refresh", json={"refresh_token": old["refresh_token"]})).status_code == 401
        assert (await c.post("/api/v1/auth/logout", headers=bearer(old["access_token"]))).status_code == 401
        assert (await c.post("/api/v1/auth/login", json={"email": "alice@example.com", "password": PASSWORD})).status_code == 401
        assert (await c.post("/api/v1/auth/login", json={"email": "alice@example.com", "password": NEW})).status_code == 200


async def test_mvp_099_token_is_single_use_and_older_tokens_die_on_a_new_request():
    app, state = build_identity_app()
    await seed_user(state)
    sent = _mailbox(state)
    async with client_for(app) as c:
        await c.post(FORGOT, json={"email": "alice@example.com"})
        await c.post(FORGOT, json={"email": "alice@example.com"})
        stale = await c.post(RESET, json={"token": sent[0][1], "new_password": NEW})
        fresh = await c.post(RESET, json={"token": sent[1][1], "new_password": NEW})
        reused = await c.post(RESET, json={"token": sent[1][1], "new_password": NEW})
    assert (stale.status_code, fresh.status_code, reused.status_code) == (400, 200, 400)
    assert reused.json()["error"]["code"] == "INVALID_RESET_TOKEN"


async def test_mvp_099_token_expires_after_30_minutes_and_is_stored_hashed():
    clock = SimpleNamespace(now=datetime.now(timezone.utc))
    store = InMemoryPasswordResetTokenStore(clock=lambda: clock.now)
    app, state = build_identity_app(reset_store=store)
    await seed_user(state)
    sent = _mailbox(state)
    async with client_for(app) as c:
        await c.post(FORGOT, json={"email": "alice@example.com"})
        assert sent[0][1] not in repr(store.__dict__)
        clock.now += timedelta(minutes=31)
        r = await c.post(RESET, json={"token": sent[0][1], "new_password": NEW})
    assert r.status_code == 400


async def test_mvp_099_reset_on_a_pending_account_proves_the_inbox_and_evicts_a_squatter_password():
    app, state = build_identity_app()
    squatter = await seed_user(state, email="victim@example.com", password="Attacker-Pass-1",
                               status=AccountStatus.PENDING_VERIFICATION, verified=False)
    sent = _mailbox(state)
    async with client_for(app) as c:
        await c.post(FORGOT, json={"email": "victim@example.com"})
        await c.post(RESET, json={"token": sent[0][1], "new_password": NEW})
        attacker = await c.post("/api/v1/auth/login", json={"email": "victim@example.com", "password": "Attacker-Pass-1"})
    user = await state.user_repository.get_by_id(squatter.user_id)
    assert (user.status, user.email_verified, attacker.status_code) == (AccountStatus.ACTIVE, True, 401)


async def test_mvp_099_reset_email_goes_to_notification_with_a_service_token(monkeypatch):
    requests: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(500 if len(requests) > 1 else 202)

    async def fake_headers(target_service, *, on_behalf_of=None):
        return {"Authorization": f"Bearer svc-{target_service}"}

    monkeypatch.setattr(password_reset, "service_auth_headers", fake_headers)
    settings = ServiceIntegrationSettings(notification_service_url="http://notification.test",
                                          frontend_url="https://app.example")
    mailer = PasswordResetMailer(settings=settings,
                                 http_client_factory=lambda: httpx.AsyncClient(transport=httpx.MockTransport(handler)))
    user = SimpleNamespace(email="alice@example.com", display_name="Alice")
    assert await mailer.send(user, "raw-token-1", expiry_minutes=30) is True
    assert await mailer.send(user, "raw-token-2", expiry_minutes=30) is None  # after a 500 nobody knows (WS-08.F6)
    first = requests[0]
    body = json.loads(first.content)
    assert str(first.url) == "http://notification.test/api/v1/notifications/email"
    assert first.headers["Authorization"] == "Bearer svc-notification-service"
    assert body["to_email"] == "alice@example.com" and body["template_type"] == "password_reset"
    assert body["priority"] == "high"
    # Anybody can ask for this mail, so it greets nobody by the stored name (WS-14.F5).
    assert body["variables"] == {"display_name": "there", "expiry_minutes": 30,
                                 "reset_link": "https://app.example/reset-password?token=raw-token-1"}


# --- Asking for a link ---


async def test_mvp_099_the_answer_to_forgot_is_out_before_the_account_is_looked_up(monkeypatch):
    """A slow answer would tell that the address is known."""
    app, state = build_identity_app()
    await seed_user(state)
    steps: list[str] = []
    lookup = state.user_repository.get_by_email

    async def get_by_email(email):
        steps.append("lookup")
        return await lookup(email)

    async def watched(scope, receive, send):
        async def noted(message):
            await send(message)
            if message["type"] == "http.response.body" and not message.get("more_body"):
                steps.append("answered")

        await app(scope, receive, noted)

    monkeypatch.setattr(state.user_repository, "get_by_email", get_by_email)
    async with client_for(watched) as c:
        await c.post(FORGOT, json={"email": ALICE})
    assert steps[-2:] == ["answered", "lookup"] and steps.count("lookup") == 1 and len(_mailbox(state)) == 1


async def test_mvp_099_a_fourth_link_within_an_hour_is_not_sent_and_the_answer_does_not_tell():
    app, state = build_identity_app()
    await seed_user(state)
    await seed_user(state, email="bob@example.com")
    async with client_for(app) as c:
        answers = [await c.post(FORGOT, json={"email": spelling})
                   for spelling in (ALICE, "ALICE@example.com", "Alice@Example.com", ALICE)]
        assert {(r.status_code, r.text) for r in answers} == {(202, '{"status":"accepted"}')}
        assert len(_mailbox(state)) == 3
        assert (await _reset(c, _mailbox(state)[-1][1])).status_code == 200  # the last link sent still works
        await _link(c, state, "bob@example.com")
    assert api_auth._resend_email_allowed(ALICE)  # the budget of the verification mails is another one


async def test_mvp_099_a_provisioned_address_that_registration_would_refuse_gets_its_link():
    app, state = build_identity_app()
    await seed_user(state, email="doc@clinic.invalid", role=UserRole.CLINICIAN)
    async with client_for(app) as c:
        assert (await c.post(FORGOT, json={"email": "Doc@Clinic.invalid"})).status_code == 202
    assert [email for email, _token, _minutes in _mailbox(state)] == ["doc@clinic.invalid"]


async def test_mvp_099_an_international_domain_gets_its_link_in_either_spelling():
    """Registration stores such a domain in its ASCII form; its owner types it as they write it."""
    app, state = build_identity_app()
    await seed_user(state, email="kim@xn--bcher-kva.example")
    async with client_for(app) as c:
        for typed in ("kim@b\u00fccher.example", "Kim@B\u00dcCHER.example", "kim@xn--bcher-kva.example"):
            assert (await c.post(FORGOT, json={"email": typed})).status_code == 202
    assert [email for email, _token, _minutes in _mailbox(state)] == ["kim@xn--bcher-kva.example"] * 3


@pytest.mark.parametrize("broken", ["lookup", "issue", "mail"])
async def test_mvp_099_a_failure_behind_forgot_changes_no_answer_and_logs_no_secret(monkeypatch, broken):
    app, state = build_identity_app()
    user = await seed_user(state)
    target = {"lookup": (state.user_repository, "get_by_email"), "issue": (state.password_reset_store, "issue"),
              "mail": (state.reset_mailer, "send")}[broken]
    monkeypatch.setattr(*target, _down)
    async with client_for(app) as c:
        with capture_logs() as logs:
            r = await c.post(FORGOT, json={"email": ALICE})
    assert (r.status_code, r.json()) == (202, {"status": "accepted"})
    [line] = [entry for entry in logs if entry["log_level"] in ("warning", "error")]
    assert (line["event"], line["error_type"]) == ("password_reset_request_failed", "ConnectionError")
    assert "synthetic-secret" not in repr(logs) and ALICE not in repr(logs)
    assert line.get("user_id") == (None if broken == "lookup" else str(user.user_id))


async def test_mvp_099_neither_route_logs_the_token_or_the_address():
    app, state = build_identity_app()
    await seed_user(state)
    async with client_for(app) as c:
        with capture_logs() as logs:
            token = await _link(c, state)
            assert (await _reset(c, token)).status_code == 200
            assert (await _reset(c, token)).status_code == 400
            await c.post(FORGOT, json={"email": "ghost@example.com"})
    said = repr(logs)
    assert "password_reset_completed" in said
    for secret in (token, password_reset.hash_reset_token(token), ALICE, "ghost@example.com", NEW):
        assert secret not in said


@pytest.mark.parametrize("body", [{}, {"email": ""}, {"email": "a" * 256}, {"email": "\ud800@example.com"}])
async def test_mvp_099_forgot_refuses_what_is_no_address_field(body):
    app, _state = build_identity_app()
    async with client_for(app) as c:
        r = await c.post(FORGOT, content=json.dumps(body), headers={"Content-Type": "application/json"})
    assert _error(r) == (422, "VALIDATION_ERROR")


# --- The mail ---


async def test_mvp_099_a_mail_that_is_not_accepted_logs_a_code_and_nothing_else(monkeypatch):
    async def fake_headers(target_service, *, on_behalf_of=None):
        return {}

    def unreachable(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError(f"no route to {request.url} with {request.content!r}")

    async def no_token(target_service, *, on_behalf_of=None):
        raise RuntimeError("raw-token alice@example.com")

    settings = ServiceIntegrationSettings(notification_service_url="http://notification.test", frontend_url="https://app.example")
    user, lines = SimpleNamespace(email=ALICE, display_name="Alice"), []
    for handler, headers, sent in (  # after a 502 nobody knows (WS-08.F6)
            (lambda _: httpx.Response(502), fake_headers, None), (lambda _: httpx.Response(302), fake_headers, False),
            (unreachable, fake_headers, False), (unreachable, no_token, False)):
        monkeypatch.setattr(password_reset, "service_auth_headers", headers)
        mailer = PasswordResetMailer(
            settings=settings, http_client_factory=lambda h=handler: httpx.AsyncClient(transport=httpx.MockTransport(h)))
        with capture_logs() as logs:
            assert await mailer.send(user, "raw-token", expiry_minutes=30) is sent
        lines += logs
    assert lines == [{"event": "password_reset_email_failed", "log_level": "warning", **why} for why in (
        {"status": 502}, {"status": 302}, {"error_type": "ConnectError"}, {"error_type": "RuntimeError"})]


async def test_mvp_099_the_link_is_one_url_whatever_the_settings_and_the_token_hold(monkeypatch):
    bodies = []

    async def fake_headers(target_service, *, on_behalf_of=None):
        return {}

    def handler(request: httpx.Request) -> httpx.Response:
        bodies.append(json.loads(request.content))
        return httpx.Response(202)

    monkeypatch.setattr(password_reset, "service_auth_headers", fake_headers)
    mailer = PasswordResetMailer(
        settings=ServiceIntegrationSettings(notification_service_url="http://n.test", frontend_url="https://app.example/"),
        http_client_factory=lambda: httpx.AsyncClient(transport=httpx.MockTransport(handler)))
    assert await mailer.send(SimpleNamespace(email=ALICE, display_name="A"), "a+b&c", expiry_minutes=30)
    link = bodies[0]["variables"]["reset_link"]
    assert link.startswith("https://app.example/reset-password?") and parse_qs(urlsplit(link).query) == {"token": ["a+b&c"]}


async def test_mvp_099_no_mail_builds_a_client_or_a_tls_context_of_its_own(monkeypatch):
    """Building one holds every other request up for some 10 ms, and only for an address that has an account: a stranger who
    asks for something else right after ``forgot`` could tell. The mails of register, login and resend are sent in the same way."""
    built: list[str] = []
    sent: list[str] = []
    new_client, new_context = httpx.AsyncClient.__init__, ssl.create_default_context

    def client_init(self, *args, **kwargs):
        built.append("client")
        new_client(self, *args, **kwargs)

    def tls_context(*args, **kwargs):
        built.append("tls")
        return new_context(*args, **kwargs)

    async def handle(self, request: httpx.Request) -> httpx.Response:
        sent.append(json.loads(request.content)["template_type"])
        return httpx.Response(202)

    async def fake_headers(target_service, *, on_behalf_of=None):
        return {}

    monkeypatch.setattr(httpx.AsyncClient, "__init__", client_init)
    monkeypatch.setattr(ssl, "create_default_context", tls_context)
    monkeypatch.setattr(httpx.AsyncHTTPTransport, "handle_async_request", handle)
    monkeypatch.setattr(password_reset, "service_auth_headers", fake_headers)
    monkeypatch.setattr(domain_service, "service_auth_headers", fake_headers)
    runtime = fake_runtime(redis=None)
    state = await main.build_user_service_state(runtime, FastAPI())
    monkeypatch.setattr(state.user_service, "_account_tokens", InMemoryAccountTokenRepository())
    assert built.count("client") == 1 and "tls" in built  # at the start-up, where nobody waits
    built.clear()
    user = User(email=ALICE, password_hash="h", display_name="Alice")
    for _ in range(2):
        assert await state.password_reset._mailer.send(user, "raw-token", expiry_minutes=30)
        assert await state.user_service.send_verification_email(user)
        assert await state.user_service.send_account_exists_email(user)
    assert sent == ["password_reset", "email_verification", "account_exists"] * 2 and built == []
    await runtime.shutdowns["mail_client"]()
    assert await state.password_reset._mailer.send(user, "raw-token", expiry_minutes=30) is False  # closed


async def test_mvp_099_the_mail_client_drops_an_idle_connection_before_the_other_side_does():
    """uvicorn closes one after 5 s. A mail that met the close would be lost: nothing sends it again."""
    runtime = fake_runtime(redis=None)
    state = await main.build_user_service_state(runtime, FastAPI())
    async with state.password_reset._mailer._http_client_factory() as client:
        assert client._transport._pool._keepalive_expiry < 5
        assert client.timeout == httpx.Timeout(state.user_service._integration_settings.request_timeout)
    assert not client.is_closed
    await runtime.shutdowns["mail_client"]()
    assert client.is_closed


# --- Setting the password ---


async def test_mvp_099_unknown_used_expired_and_ended_give_the_same_answer():
    clock = SimpleNamespace(now=datetime.now(timezone.utc))
    app, state = build_identity_app(reset_store=InMemoryPasswordResetTokenStore(clock=lambda: clock.now))
    await seed_user(state)
    ended = await seed_user(state, email="bob@example.com")
    await seed_user(state, email="cleo@example.com")
    async with client_for(app) as c:
        used, gone = await _link(c, state), await _link(c, state, "bob@example.com")
        expired = await _link(c, state, "cleo@example.com")
        assert (await _reset(c, used)).status_code == 200
        await state.user_repository.anonymize(ended.user_id)
        answers = [await _reset(c, gone)]
        clock.now += timedelta(minutes=31)
        answers += [await _reset(c, token) for token in ("never-issued", used, expired)]
    assert {_error(r) for r in answers} == {(400, "INVALID_RESET_TOKEN")}
    assert len({re.sub(r'"request_id":"[^"]*"', "", r.text) for r in answers}) == 1


@pytest.mark.parametrize("weak", ["Short-1", "no-capital-1", "NO-SMALL-1", "No-Digit-Here", "Aa1" + "x" * 126])
async def test_mvp_099_a_weak_password_is_refused_and_does_not_use_the_link_up(weak):
    app, state = build_identity_app()
    await seed_user(state)
    async with client_for(app) as c:
        token = await _link(c, state)
        assert _error(await _reset(c, token, weak)) == (422, "VALIDATION_ERROR")
        assert (await _reset(c, token)).status_code == 200


def test_mvp_099_one_rule_decides_every_password_that_a_user_chooses():
    assert api_auth.validate_password_strength(NEW) == NEW
    for weak in ("Aa1-567", "no-capital-1", "NO-SMALL-1", "No-Digit-Here"):
        with pytest.raises(ValueError, match="Password must"):
            api_auth.validate_password_strength(weak)


@pytest.mark.parametrize("broken", ["hash", "account", "store"])
async def test_mvp_099_a_reset_that_cannot_be_stored_leaves_the_link_good(monkeypatch, broken):
    app, state = build_identity_app()
    user = await seed_user(state)
    async with client_for(app) as c:
        token = await _link(c, state)
        with monkeypatch.context() as patch, capture_logs() as logs:
            patch.setattr(*{"hash": (state.password_service, "hash_password_async"),
                            "account": (state.user_repository, "reset_password"),
                            "store": (state.password_reset_store, "complete_reset")}[broken], _down)
            r = await _reset(c, token)
        assert _error(r) == (503, "IDENTITY_BACKEND_UNAVAILABLE") and "changed" not in r.json()["error"]["message"]
        assert "synthetic-secret" not in r.text + repr(logs) and token not in repr(logs)
        assert (await state.user_repository.get_by_id(user.user_id)).password_hash == user.password_hash
        assert (await _reset(c, token)).status_code == 200


async def test_mvp_099_of_parallel_uses_of_one_link_one_sets_the_password():
    app, state = build_identity_app()
    await seed_user(state)
    async with client_for(app) as c:
        token = await _link(c, state)
        answers = await asyncio.gather(*(_reset(c, token, f"{NEW}{i}") for i in range(5)))
        assert sorted(r.status_code for r in answers) == [200, 400, 400, 400, 400]
        [winner] = [i for i, r in enumerate(answers) if r.status_code == 200]
        await login(c, password=f"{NEW}{winner}")


async def test_mvp_099_a_reset_opens_a_locked_account():
    app, state = build_identity_app()
    await seed_user(state)
    async with client_for(app) as c:
        for _ in range(5):
            await c.post(LOGIN, json={"email": ALICE, "password": "Wrong-Horse-1"})
        assert (await c.post(LOGIN, json={"email": ALICE, "password": PASSWORD})).status_code == 401
        assert (await _reset(c, await _link(c, state))).status_code == 200
        await login(c, password=NEW)


@pytest.mark.parametrize("status", [AccountStatus.SUSPENDED, AccountStatus.INACTIVE])
async def test_mvp_099_a_stopped_account_stays_stopped(status):
    app, state = build_identity_app()
    user = await seed_user(state, status=status)
    async with client_for(app) as c:
        assert (await _reset(c, await _link(c, state))).status_code == 200
        assert _error(await c.post(LOGIN, json={"email": ALICE, "password": NEW})) == (401, "INVALID_CREDENTIALS")
    assert (await state.user_repository.get_by_id(user.user_id)).status is status


async def test_mvp_099_a_reset_gives_no_session_and_does_not_skip_the_second_factor():
    app, state = build_identity_app()
    user = await seed_user(state, role=UserRole.CLINICIAN)  # of a user the first reset takes the factor off (WS-08.F6)
    await seed_totp(state, user)
    async with client_for(app) as c:
        r = await _reset(c, await _link(c, state))
        assert (r.status_code, r.json(), dict(r.cookies)) == (200, {"status": "password_reset"}, {})
        assert await state.session_manager.get_user_sessions(user.user_id) == []
        answer = (await c.post(LOGIN, json={"email": ALICE, "password": NEW})).json()
    assert answer["mfa_required"] is True and "access_token" not in answer
    assert await state.mfa_service.has_confirmed_factor(user.user_id)


async def test_mvp_099_a_reset_ends_an_unused_setup_link_and_every_other_reset_link():
    """Whoever still holds the link of an operator must not set a password over the new one."""
    app, state = build_identity_app()
    app.include_router(users_router, prefix="/api/v1")
    user = await seed_user(state, email="doc@example.com", role=UserRole.CLINICIAN)
    other = await seed_user(state, email="doc2@example.com", role=UserRole.CLINICIAN)
    setup = await state.account_token_repository.issue(user.user_id, "account_setup", timedelta(hours=72))
    kept = await state.account_token_repository.issue(other.user_id, "account_setup", timedelta(hours=72))
    async with client_for(app) as c:
        token = await _link(c, state, "doc@example.com")
        assert (await _reset(c, token)).status_code == 200
        assert (await c.post(SETUP, json={"token": setup, "new_password": "Other-Horse-5"})).status_code == 400
        assert (await c.post(SETUP, json={"token": kept, "new_password": "Other-Horse-5"})).status_code == 204
        assert (await c.post(LOGIN, json={"email": "doc@example.com", "password": NEW})).status_code == 200


async def test_mvp_099_devices_that_could_not_be_logged_out_are_reported_and_a_second_reset_ends_them(monkeypatch):
    app, state = build_identity_app()
    user = await seed_user(state)
    async with client_for(app) as c:
        old = await login(c)
        with monkeypatch.context() as patch:
            patch.setattr(state.session_manager, "revoke_all_user_sessions", _down)
            r = await _reset(c, await _link(c, state))
        assert _error(r) == (503, "IDENTITY_BACKEND_UNAVAILABLE")
        assert r.json()["error"]["message"].startswith(
            "Your password was changed, but your devices could not be logged out")
        assert (await state.user_repository.get_by_id(user.user_id)).password_hash != user.password_hash
        assert (await _reset(c, await _link(c, state))).status_code == 200
        assert (await c.post("/api/v1/auth/refresh", json={"refresh_token": old["refresh_token"]})).status_code == 401


@pytest.mark.parametrize("route, body", [(FORGOT, {"email": ALICE}), (RESET, {"token": "x", "new_password": NEW})])
async def test_mvp_099_without_a_store_both_routes_are_an_outage(route, body):
    app, _state = build_identity_app(password_reset=None)
    async with client_for(app) as c:
        assert _error(await c.post(route, json=body)) == (503, "IDENTITY_BACKEND_UNAVAILABLE")


async def test_mvp_099_the_owner_of_an_address_that_a_stranger_registered_can_link_google_after_a_reset():
    app, state = build_identity_app()
    user = await seed_user(state, password="Attacker-Pass-1", status=AccountStatus.PENDING_VERIFICATION, verified=False)
    enable_google_oauth(state, identity=GoogleIdentity(provider_user_id="g-1", email=ALICE, email_verified=True))
    async with client_for(app) as c:
        assert (await _reset(c, await _link(c, state))).status_code == 200
        code = parse_qs(urlsplit((await google_round_trip(c)).headers["location"]).query)["link_code"][0]
        r = await c.post("/api/v1/auth/oauth/google/link", json={"link_code": code, "password": NEW})
    assert r.status_code == 200 and "access_token" in r.json()
    assert await state.oauth_account_repository.get_user_id("google", "g-1") == user.user_id


# --- The audit trail (hand-offs 1202, 1205) ---


async def test_mvp_099_a_reset_and_a_refused_link_are_audited(monkeypatch):
    app, state = build_identity_app()
    user = await seed_user(state)
    async with client_for(app) as c:
        token = await _link(c, state)
        spy = install_audit_spy(monkeypatch)
        assert (await _reset(c, token)).status_code == 200
        assert (await _reset(c, token)).status_code == 400
        token = await _link(c, state)
        with monkeypatch.context() as patch:
            patch.setattr(state.session_manager, "revoke_all_user_sessions", _down)
            assert (await _reset(c, token)).status_code == 503
    done, refused, half = spy.calls
    for row in (done, half):
        assert (row["event_type"], row["outcome"], row["subject_user_id"]) == (
            E.AUTH_PASSWORD_RESET, O.SUCCESS, str(user.user_id))
    assert (refused["event_type"], refused["outcome"], refused["actor_id"], refused["details"]) == (
        E.AUTH_LOGIN_FAILED, O.DENIED, "anonymous", {"reason_code": "password_reset_refused"})
    assert {row["action"] for row in spy.calls} == {f"POST {RESET}"}


async def test_mvp_099_a_reset_that_the_store_did_not_confirm_leaves_an_anonymous_error_row(monkeypatch):
    """The password may be reset all the same: only the answer of the store was lost."""
    app, state = build_identity_app()
    await seed_user(state)
    async with client_for(app) as c:
        token = await _link(c, state)
        spy = install_audit_spy(monkeypatch)
        monkeypatch.setattr(state.password_reset_store, "complete_reset", _down)
        assert (await _reset(c, token)).status_code == 503
    [row] = spy.calls
    assert (row["event_type"], row["outcome"], row["actor_id"], row["action"], row["details"]) == (
        E.AUTH_PASSWORD_RESET, O.ERROR, "anonymous", f"POST {RESET}", {"reason_code": "password_reset_unavailable"})


async def test_mvp_099_a_used_setup_link_is_audited_with_its_account(monkeypatch):
    app, state = build_identity_app()
    app.include_router(users_router, prefix="/api/v1")
    user = await seed_user(state, role=UserRole.CLINICIAN)
    token = await state.account_token_repository.issue(user.user_id, "account_setup", timedelta(hours=72))
    spy = install_audit_spy(monkeypatch)
    async with client_for(app) as c:
        answers = [await c.post(SETUP, json={"token": token, "new_password": NEW}) for _ in range(2)]
        with monkeypatch.context() as patch:
            patch.setattr(state.account_token_repository, "complete_account_setup", _down)
            answers.append(await c.post(SETUP, json={"token": token, "new_password": NEW}))
    assert [r.status_code for r in answers] == [204, 400, 500]
    done, refused, failed = spy.calls
    assert (failed["event_type"], failed["outcome"], failed["details"]) == (
        E.AUTH_PASSWORD_CHANGED, O.ERROR, {"reason_code": "account_setup_unavailable"})
    assert (done["event_type"], done["outcome"], done["subject_user_id"], done["details"]) == (
        E.AUTH_PASSWORD_CHANGED, O.SUCCESS, str(user.user_id), {"reason_code": "account_setup"})
    assert (refused["event_type"], refused["outcome"], refused["actor_id"], refused["details"]) == (
        E.AUTH_LOGIN_FAILED, O.DENIED, "anonymous", {"reason_code": "account_setup_refused"})
    assert done["action"] == refused["action"] == f"POST {SETUP}"


# --- The store ---


async def test_mvp_099_an_ended_or_unknown_account_gets_no_token():
    state = build_identity_state()
    service: PasswordResetService = state.password_reset
    await service.request_reset("ghost@example.com")
    assert _mailbox(state) == [] and await state.password_reset_store.delete_for_user(uuid4()) == 0


async def test_mvp_099_redeem_is_single_use_and_delete_counts_the_rows_of_this_user_only():
    store, now = InMemoryPasswordResetTokenStore(), datetime.now(timezone.utc)
    user, other = uuid4(), uuid4()
    await store.issue(user, "a" * 64, now - timedelta(seconds=1))
    assert await store.redeem("a" * 64) is None
    await store.issue(user, "b" * 64, now + timedelta(minutes=30))
    await store.issue(other, "c" * 64, now + timedelta(minutes=30))
    results = await asyncio.gather(*(store.redeem("b" * 64) for _ in range(5)))
    assert results.count(user) == 1 and results.count(None) == 4
    assert await store.delete_for_user(user) == 2 and await store.redeem("c" * 64) == other


async def test_mvp_099_a_reset_writes_only_its_own_columns():
    state = build_identity_state()
    before = await seed_user(state, status=AccountStatus.PENDING_VERIFICATION, verified=False, login_attempts=5,
                             locked_until=datetime.now(timezone.utc) + timedelta(minutes=30),
                             email_verification_token="legacy", phone_number="+15555550100", is_on_call=True)
    assert await state.user_repository.reset_password(before.user_id, "new-hash") is True
    after = await state.user_repository.get_by_id(before.user_id)
    changed = {name for name, value in after.model_dump().items() if value != getattr(before, name)}
    assert changed == {"password_hash", "login_attempts", "locked_until", "email_verified", "email_verification_token",
                       "status", "updated_at"}
    assert (after.password_hash, after.login_attempts, after.locked_until) == ("new-hash", 0, None)
    assert await state.user_repository.reset_password(uuid4(), "new-hash") is False


# --- The end of the account (hand-offs 1026, 1341, 1370) ---


@pytest.mark.parametrize("fanout", [True, False], ids=["request", "local"])
async def test_mvp_099_the_deletion_of_an_account_erases_and_counts_its_reset_links(monkeypatch, fanout):
    async def publish(event, *, conn=None) -> None:
        return None

    state = build_identity_state()
    user, other = await seed_user(state), await seed_user(state, email="bob@example.com")
    for email in (ALICE, "bob@example.com"):
        await state.password_reset.request_reset(email)
    requests = InMemoryErasureRequestRepository()
    service = UserService(
        user_repository=state.user_repository, preferences_repository=state.preferences_repository,
        consent_repository=state.consent_repository, account_token_repository=state.account_token_repository,
        oauth_account_repository=state.oauth_account_repository, mfa_repository=state.mfa_repository,
        password_reset_store=state.password_reset_store, erase_events=lambda user_id: asyncio.sleep(0, 0),
        erasure_request_repository=requests if fanout else None,
        event_plane=SimpleNamespace(publish=publish) if fanout else None)
    spy = install_audit_spy(monkeypatch)
    result = await service.delete_user(user.user_id)
    assert result.success and await state.password_reset_store.delete_for_user(user.user_id) == 0
    [row] = spy.calls
    assert "identity_reset_tokens" in row["details"]["stores"].split(",") and len(row["details"]["stores"]) == 116
    if fanout:
        assert requests.local_stores[result.erasure_request_id]["identity_reset_tokens"] == 1
    assert await state.password_reset_store.delete_for_user(other.user_id) == 1


# --- Wiring ---


def _wired_app() -> FastAPI:
    app = FastAPI()
    app.state.service = ServiceState()
    app.state.service.settings = UserServiceSettings()
    return app


def test_mvp_099_a_state_that_nobody_wired_has_no_reset():
    assert (ServiceState().password_reset, ServiceState().password_reset_store) == (None, None)


async def test_mvp_099_the_tokens_are_in_postgres_wherever_there_is_a_pool():
    app = _wired_app()
    await identity_wiring.start_identity(fake_runtime(pg_pool=object(), environment="development"), app)
    assert isinstance(app.state.service.password_reset_store, PostgresPasswordResetTokenStore)


async def test_mvp_099_strict_without_a_pool_does_not_start(monkeypatch):
    strict_token_env(monkeypatch)
    app = _wired_app()
    with pytest.raises(StartupDependencyError, match="reset"):
        await identity_wiring.start_identity(fake_runtime(redis=object(), environment="staging"), app)


async def test_mvp_099_development_without_a_pool_says_that_links_are_lost():
    app = _wired_app()
    with capture_logs() as logs:
        await identity_wiring.start_identity(fake_runtime(environment="development"), app)
    assert isinstance(app.state.service.password_reset_store, InMemoryPasswordResetTokenStore)
    assert "password_reset_store_in_memory" in [entry["event"] for entry in logs]


async def test_mvp_099_main_composes_the_reset_from_the_stores_of_the_service(monkeypatch):
    monkeypatch.setenv("USER_SERVICE_FRONTEND_URL", "https://app.example")
    app = FastAPI()
    state = await main.build_user_service_state(fake_runtime(redis=None), app)
    reset = state.password_reset
    assert isinstance(reset, PasswordResetService)
    assert (reset._store, reset._users, reset._passwords, reset._revoker) == (
        state.password_reset_store, state.user_repository, state.password_service, state.session_revoker)
    assert reset._mailer._settings is state.user_service._integration_settings
    assert state.user_service._password_resets is state.password_reset_store


async def test_mvp_099_a_database_error_is_an_outage_and_not_a_bad_link(monkeypatch):
    app, state = build_identity_app()
    await seed_user(state)

    async def refused(*args, **kwargs):
        raise RepositoryError("The password could not be reset")

    monkeypatch.setattr(state.password_reset_store, "complete_reset", refused)
    async with client_for(app) as c:
        assert _error(await _reset(c, "x")) == (503, "IDENTITY_BACKEND_UNAVAILABLE")
