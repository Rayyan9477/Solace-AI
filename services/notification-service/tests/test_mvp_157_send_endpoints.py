"""MVP-157/MVP-150 + MVP-314 (supporting): send routes are service-only, truthful about failure and leave a PHI-free record."""
from __future__ import annotations

import asyncio
import subprocess
import sys
from pathlib import Path
from unittest.mock import patch
from uuid import UUID, uuid4

import aiosmtplib
import pytest
import structlog
from fastapi import FastAPI
from fastapi.testclient import TestClient

import src.main as main
from solace_security import service_auth
from solace_security.auth import AuthSettings, InMemoryTokenBlacklist, JWTManager
from solace_security.middleware import (
    AuthenticatedService,
    _get_jwt_manager,
    find_unguarded_service_routes,
    get_current_service,
)
from solace_security.service_auth import (
    ServiceAuthSettings,
    initialize_service_auth,
    service_auth_headers,
)
from src import api
from src.domain import service as service_module
from src.domain.channels import (
    ChannelRegistry,
    ChannelType,
    DeliveryResult,
    EmailChannel,
    EmailConfig,
    PushChannel,
    PushConfig,
    SMSChannel,
    SMSConfig,
)
from src.domain.service import NotificationService
from src.domain.templates import TemplateRegistry
from src.infrastructure.delivery_repository import InMemoryDeliveryRepository

ADDRESS = "user-x@example.com"  # a .invalid address is a 422: EmailStr refuses special-use domains
PHONE = "+15550100123"
DEVICE = "device-token-synthetic-1"
VARIABLES = {"display_name": "X", "verification_link": "https://app.test/v?token=t", "expiry_hours": 24}
CONTENT = {"template_type": "email_verification", "variables": VARIABLES}
EMAIL = {"to_email": ADDRESS, **CONTENT}
BASE = "/api/v1/notifications"
# path, body, channel class, recorded kind, recorded channel
ROUTES = [
    pytest.param("/email", EMAIL, EmailChannel, "api_email", "email", id="email"),
    pytest.param("/sms", {"to_phone": PHONE, **CONTENT}, SMSChannel, "api_sms", "sms", id="sms"),
    pytest.param("/push", {"device_token": DEVICE, **CONTENT}, PushChannel, "api_push", "push", id="push"),
    pytest.param("/send", {"recipients": [{"email": ADDRESS}], **CONTENT}, EmailChannel, "api_send", "email", id="send"),
]


def _app(service_name: str = "user-service", permissions=("service:write:notification",), deliveries=None, retries: int = 3):
    registry = ChannelRegistry()
    registry.register_channel(EmailChannel(EmailConfig(max_retries=retries)))
    registry.register_channel(SMSChannel(SMSConfig()))
    registry.register_channel(PushChannel(PushConfig()))
    deliveries = deliveries or InMemoryDeliveryRepository()
    app = FastAPI()
    app.include_router(api.router)
    app.state.notification_service = NotificationService(TemplateRegistry(), registry, deliveries=deliveries)
    app.dependency_overrides[get_current_service] = lambda: AuthenticatedService(
        service_name=service_name, permissions=list(permissions))
    return app, deliveries


def _result(success: bool) -> DeliveryResult:
    return DeliveryResult(channel_type=ChannelType.EMAIL, recipient=ADDRESS, success=success,
                          error_message=None if success else "SMTPRecipientsRefused")


def _carries_no_recipient(text: str) -> bool:
    return not any(value in text for value in (ADDRESS, PHONE, DEVICE, VARIABLES["verification_link"]))


class _Attempts(InMemoryDeliveryRepository):
    """Also keeps what each attempt was recorded with."""

    def __init__(self) -> None:
        super().__init__()
        self.claims: list[dict] = []
        self.attempts: list[dict] = []

    async def claim(self, **fields):
        self.claims.append(fields)
        return await super().claim(**fields)

    async def record_attempt(self, claim, **fields) -> None:
        self.attempts.append(fields)
        await super().record_attempt(claim, **fields)


def test_mvp_314_every_service_route_checks_a_permission() -> None:
    assert find_unguarded_service_routes(_app()[0]) == []


@pytest.mark.parametrize("path,body,channel,kind,channel_name", ROUTES)
def test_mvp_157_callers_without_the_grant_are_refused(path, body, channel, kind, channel_name) -> None:
    app, deliveries = _app(service_name="analytics-service", permissions=())
    with patch.object(channel, "send", return_value=_result(True)) as send:
        assert TestClient(app).post(BASE + path, json=body).status_code == 403
    assert not send.called and deliveries.records() == []


@pytest.mark.parametrize("path,body,channel,kind,channel_name", ROUTES)
@pytest.mark.parametrize("success,status", [(True, 202), (False, 502)])
def test_mvp_157_status_reflects_delivery(success, status, path, body, channel, kind, channel_name) -> None:
    app, _ = _app()
    with patch.object(channel, "send", return_value=_result(success)):
        r = TestClient(app).post(BASE + path, json=body)
    assert r.status_code == status
    if not success:
        assert r.json() == {"error": {
            "code": "DELIVERY_FAILED", "message": "Notification delivery failed", "request_id": None}}


@pytest.mark.parametrize("path,body,channel,kind,channel_name", ROUTES)
def test_mvp_150_api_sends_are_recorded_without_body_or_address(path, body, channel, kind, channel_name) -> None:
    app, deliveries = _app(deliveries=_Attempts())
    with patch.object(channel, "send", return_value=_result(True)):
        TestClient(app).post(BASE + path, json=body)
    [record] = deliveries.records()
    assert (record.kind, record.channel, record.template_id, record.recipient_hash, record.title, record.status) == (
        kind, channel_name, "email_verification", None, None, "DELIVERED")
    assert len(deliveries.attempts) == 1 and _carries_no_recipient(repr((record, deliveries.claims, deliveries.attempts)))


@pytest.mark.parametrize("path,body,channel,kind,channel_name", ROUTES)
@pytest.mark.parametrize("success", [True, False])
def test_review_focus_4_send_logs_never_carry_the_address(success, path, body, channel, kind, channel_name) -> None:
    app, _ = _app()
    with patch.object(channel, "send", return_value=_result(success)), structlog.testing.capture_logs() as logs:
        TestClient(app).post(BASE + path, json=body)
    [line] = [entry for entry in logs if entry["event"].startswith("api_send_")]
    assert (line["template"], line["recipients"], line["service"]) == ("email_verification", 1, "user-service")
    assert _carries_no_recipient(repr(logs))


@pytest.mark.parametrize("path,body,channel,kind,channel_name", ROUTES)
def test_review_focus_4_the_log_and_the_record_name_what_this_request_asked(path, body, channel, kind, channel_name) -> None:
    """A second template and a second caller: a fixed value in the log or in the record would pass everywhere else."""
    app, deliveries = _app(service_name="other-service")
    other = {**body, "template_type": "welcome",
             "variables": {"display_name": "X", "getting_started_link": "https://app.test/start"}}
    with patch.object(channel, "send", return_value=_result(True)), structlog.testing.capture_logs() as logs:
        assert TestClient(app).post(BASE + path, json=other).status_code == 202
    [line] = [entry for entry in logs if entry["event"].startswith("api_send_")]
    assert (line["template"], line["service"]) == ("welcome", "other-service")
    assert [record.template_id for record in deliveries.records()] == ["welcome"]


def test_mvp_157_a_relay_reply_that_quotes_the_address_stays_out_of_the_answer_the_log_and_the_record() -> None:
    """The whole path with the real channel: only the relay is replaced."""
    refused = aiosmtplib.SMTPRecipientsRefused([aiosmtplib.SMTPRecipientRefused(550, f"<{ADDRESS}> unknown", ADDRESS)])
    app, deliveries = _app(deliveries=_Attempts(), retries=0)
    with patch.object(aiosmtplib, "SMTP", side_effect=refused), structlog.testing.capture_logs() as logs:
        r = TestClient(app).post(BASE + "/email", json=EMAIL)
    [attempt] = deliveries.attempts
    assert (r.status_code, attempt["delivered"], attempt["error_code"]) == (502, False, "SMTPRecipientsRefused")
    assert [record.status for record in deliveries.records()] == ["FAILED"]
    assert _carries_no_recipient(repr((r.text, logs, deliveries.records(), deliveries.claims, deliveries.attempts)))


def test_mvp_157_a_template_name_that_is_not_one_is_not_logged() -> None:
    """The field is free text until it is parsed, so a confused caller could put an address in it."""
    with structlog.testing.capture_logs() as logs:
        r = TestClient(_app()[0]).post(BASE + "/email", json={**EMAIL, "template_type": ADDRESS})
    assert r.status_code == 400 and _carries_no_recipient(repr(logs))


@pytest.mark.parametrize("body", [
    pytest.param({"recipients": [{"email": ADDRESS}], "template_type": "email_verification"}, id="template-error"),
    pytest.param({"recipients": [{"phone": PHONE}], **CONTENT}, id="no-target"),
])
def test_mvp_157_nothing_attempted_is_a_failure_and_leaves_no_record(body) -> None:
    app, deliveries = _app()
    r = TestClient(app).post(BASE + "/send", json=body)
    assert (r.status_code, r.json()["error"]["code"]) == (502, "DELIVERY_FAILED")
    assert deliveries.records() == []


def test_mvp_157_one_delivery_of_two_is_accepted_and_both_are_recorded() -> None:
    subject = uuid4()
    app, deliveries = _app()
    recipients = [{"email": ADDRESS, "user_id": str(subject)}, {"email": "user-y@example.com"}]
    with (patch.object(EmailChannel, "send", side_effect=[_result(True), _result(False)]),
          structlog.testing.capture_logs() as logs):
        r = TestClient(app).post(BASE + "/send", json={"recipients": recipients, **CONTENT})
    assert [entry["recipients"] for entry in logs if entry["event"] == "api_send_notification"] == [2]
    assert (r.status_code, r.json()["status"]) == (202, "partially_delivered")
    assert [(record.subject_user_id, record.status) for record in deliveries.records()] == [
        (subject, "DELIVERED"), (None, "FAILED")]


@pytest.mark.parametrize("registered,code", [(False, "ChannelNotConfigured"), (True, "ChannelUnavailable")])
def test_mvp_150_a_channel_that_cannot_send_is_recorded_with_a_code(registered, code) -> None:
    registry = ChannelRegistry()
    if registered:
        registry.register_channel(EmailChannel(EmailConfig(enabled=False)))
    app, _ = _app()
    deliveries = _Attempts()
    app.state.notification_service = NotificationService(TemplateRegistry(), registry, deliveries=deliveries)
    assert TestClient(app).post(BASE + "/email", json=EMAIL).status_code == 502
    assert [attempt["error_code"] for attempt in deliveries.attempts] == [code]


def test_mvp_150_a_channel_that_raises_is_recorded_by_class_name() -> None:
    app, deliveries = _app(deliveries=_Attempts())
    with patch.object(EmailChannel, "send", side_effect=RuntimeError(ADDRESS)), structlog.testing.capture_logs() as logs:
        assert TestClient(app).post(BASE + "/email", json=EMAIL).status_code == 502
    assert [attempt["error_code"] for attempt in deliveries.attempts] == ["RuntimeError"]
    assert _carries_no_recipient(repr(logs))


@pytest.mark.parametrize("broken", ["claim", "record_attempt"])
@pytest.mark.parametrize("success,status", [(True, 202), (False, 502)])
def test_mvp_157_a_store_failure_never_changes_the_answer(broken, success, status) -> None:
    """An error after a mail that went out would make the caller send it again."""
    app, deliveries = _app()
    with (patch.object(deliveries, broken, side_effect=OSError(ADDRESS)),
          patch.object(EmailChannel, "send", return_value=_result(success)) as send,
          structlog.testing.capture_logs() as logs):
        r = TestClient(app).post(BASE + "/email", json=EMAIL)
    assert r.status_code == status and send.call_count == 1
    [line] = [entry for entry in logs if entry["event"] == "notification_record_failed"]
    assert line["error_type"] == "OSError" and _carries_no_recipient(repr(logs))


@pytest.mark.parametrize("stuck", ["claim", "record_attempt"])
def test_mvp_157_a_store_that_hangs_holds_neither_the_mail_nor_the_answer(stuck, monkeypatch) -> None:
    async def _hang(*args, **fields):
        await asyncio.sleep(30)

    monkeypatch.setattr(service_module, "RECORD_TIMEOUT_SECONDS", 0.05)
    app, deliveries = _app()
    monkeypatch.setattr(deliveries, stuck, _hang)
    with patch.object(EmailChannel, "send", return_value=_result(True)) as send:
        r = TestClient(app).post(BASE + "/email", json=EMAIL)
    assert r.status_code == 202 and send.call_count == 1 and r.elapsed.total_seconds() < 5


def test_mvp_157_without_solace_security_the_send_routes_deny() -> None:
    """The fallback stubs of ``api.py`` raise instead of letting a caller through."""
    root = Path(__file__).resolve().parents[3]
    code = (
        "import sys, warnings; warnings.simplefilter('ignore')\n"
        f"sys.path[:0] = [{str(root / 'services/notification-service')!r}, {str(root / 'src')!r}]\n"
        "sys.modules['solace_security'] = None\n"
        "from fastapi import FastAPI\n"
        "from fastapi.testclient import TestClient\n"
        "from src import api\n"
        "class Service:\n"
        "    def __getattr__(self, name): raise SystemExit('the stub let the call through')\n"
        "app = FastAPI(); app.include_router(api.router); app.state.notification_service = Service()\n"
        "client = TestClient(app)\n"
        "bodies = {'email': {'to_email': 'a@example.com'}, 'sms': {'to_phone': '+15550100123'},\n"
        "          'push': {'device_token': 'device-token-1'}, 'send': {'recipients': [{'email': 'a@example.com'}]}}\n"
        "for path, body in bodies.items():\n"
        "    try: client.post(f'/api/v1/notifications/{path}', json={'template_type': 'welcome', **body})\n"
        "    except NotImplementedError: print('denied', path)\n")
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=120)  # noqa: S603
    assert done.returncode == 0, done.stderr[-2000:]
    assert [line for line in done.stdout.splitlines() if line.startswith("denied")] == [
        "denied email", "denied sms", "denied push", "denied send"]


# ---------------------------------------------------------------------- the real app and real tokens


@pytest.fixture
def signing_key(monkeypatch):
    """One synthetic key for the minting side and for the receiving middleware."""
    monkeypatch.setenv("AUTH_SECRET_KEY", "synthetic-signing-key-for-tests-0123456789")
    monkeypatch.setenv("AUTH_BLACKLIST_BACKEND", "memory")
    monkeypatch.setenv("EVENTS_ENABLED", "false")
    monkeypatch.setattr(service_auth, "_service_token_manager", None)
    _get_jwt_manager.cache_clear()
    yield
    _get_jwt_manager.cache_clear()


def _headers(service_name: str, **kwargs) -> dict[str, str]:
    """What a process with this identity sends to notification-service."""
    initialize_service_auth(service_settings=ServiceAuthSettings(service_name=service_name))
    return asyncio.run(service_auth_headers("notification-service", **kwargs))


def _minter() -> JWTManager:
    return JWTManager(AuthSettings(), token_blacklist=InMemoryTokenBlacklist())


def _post(headers: dict[str, str], *, success: bool = True):
    """POST /email on the app as it runs, lifespan included; the answer, the records and whether a mail was tried."""
    with TestClient(main.app) as client, patch.object(EmailChannel, "send", return_value=_result(success)) as send:
        response = client.post(BASE + "/email", json=EMAIL, headers=headers)
        return response, main.app.state.deliveries.records(), send.call_count


def test_mvp_157_the_plain_token_of_user_service_is_accepted_and_the_send_is_recorded(signing_key) -> None:
    response, records, sent = _post(_headers("user-service"))
    assert (response.status_code, sent) == (202, 1), response.text
    assert [(r.kind, r.template_id, r.status) for r in records] == [("api_email", "email_verification", "DELIVERED")]


def test_mvp_157_user_service_is_told_about_a_failed_delivery(signing_key) -> None:
    response, records, _ = _post(_headers("user-service") | {"X-Request-ID": "req-1312"}, success=False)
    assert response.status_code == 502
    assert response.json()["error"] == {
        "code": "DELIVERY_FAILED", "message": "Notification delivery failed", "request_id": "req-1312"}
    assert [r.status for r in records] == ["FAILED"]


def test_mvp_157_the_failure_never_echoes_a_request_id_that_the_runtime_replaced(signing_key) -> None:
    response, _, _ = _post(_headers("user-service") | {"X-Request-ID": ADDRESS}, success=False)
    assert response.status_code == 502 and ADDRESS not in response.text
    assert UUID(response.json()["error"]["request_id"])


@pytest.mark.parametrize("service_name", ["safety-service", "orchestrator-service", "analytics-service"])
def test_mvp_157_a_real_token_without_the_grant_is_403(signing_key, service_name) -> None:
    """D-28: safety-service in particular does not hold the permission."""
    response, records, sent = _post(_headers(service_name))
    assert (response.status_code, records, sent) == (403, [], 0)


def test_mvp_157_a_claimed_permission_does_not_help(signing_key) -> None:
    forged = _minter().create_service_token("safety-service", permissions=["service:write:notification"])
    response, _, sent = _post({"Authorization": f"Bearer {forged}"})
    assert (response.status_code, sent) == (403, 0)


def test_mvp_157_no_token_and_a_user_token_are_401(signing_key) -> None:
    """An admin or a clinician could send before; now only a service can."""
    admin = _minter().create_access_token(user_id=str(uuid4()), roles=["admin", "clinician"])
    for headers in ({}, {"Authorization": f"Bearer {admin}"}):
        response, records, sent = _post(headers)
        assert (response.status_code, records, sent) == (401, [], 0)
