"""MVP-288/289/291: unsupported channels never count as delivered; push cannot be half-enabled; no stub auth.

The hand-off of WS-13.17 is here too: what the SMS channel may carry, and the ``sms`` series and runbook line of the
crisis delivery alert.
"""
from __future__ import annotations

import ast
import subprocess
import sys
from pathlib import Path
from unittest.mock import patch

import httpx
import pytest
import structlog

import src.main as main
from solace_infrastructure.runtime import StartupDependencyError
from src.domain.channels import (
    ChannelRegistry,
    ChannelType,
    DeliveryResult,
    EmailChannel,
    EmailConfig,
    SMSChannel,
    SMSConfig,
)
from src.domain.service import (
    NotificationRecipient,
    NotificationRequest,
    NotificationService,
    NotificationStatus,
)
from src.domain.templates import TemplateRegistry, TemplateType
from src.infrastructure.delivery_repository import InMemoryDeliveryRepository

SERVICE = Path(__file__).resolve().parents[1]
ROOT = Path(__file__).resolve().parents[3]
API = SERVICE / "src" / "api.py"
ADDRESS = "user-x@test.invalid"
WELCOME = {"display_name": "X", "getting_started_link": "https://app.test"}


def _service(deliveries=None) -> NotificationService:
    registry = ChannelRegistry()
    registry.register_channel(EmailChannel(EmailConfig()))
    return NotificationService(TemplateRegistry(), registry, deliveries=deliveries)


def _ok() -> DeliveryResult:
    return DeliveryResult(channel_type=ChannelType.EMAIL, recipient=ADDRESS, success=True)


async def _send(service: NotificationService, channels, recipients=None):
    with patch.object(EmailChannel, "send", return_value=_ok()):
        return await service.send_notification(NotificationRequest(
            template_type=TemplateType.WELCOME, recipients=recipients or [NotificationRecipient(email=ADDRESS)],
            channels=channels, variables=WELCOME))


async def test_mvp_288_mixed_webhook_request_is_not_reported_delivered() -> None:
    result = await _send(_service(), [ChannelType.EMAIL, ChannelType.WEBHOOK])
    assert (result.status, result.successful_deliveries, result.failed_deliveries) == (
        NotificationStatus.PARTIALLY_DELIVERED, 1, 1)


async def test_mvp_288_every_missing_target_is_a_failure_logged_once_and_not_recorded() -> None:
    deliveries = InMemoryDeliveryRepository()
    recipients = [NotificationRecipient(email=ADDRESS), NotificationRecipient(email="user-y@test.invalid")]
    with structlog.testing.capture_logs() as logs:
        result = await _send(_service(deliveries), [ChannelType.EMAIL, ChannelType.SMS], recipients)
    assert (result.status, result.successful_deliveries, result.failed_deliveries) == (
        NotificationStatus.PARTIALLY_DELIVERED, 2, 2)
    [line] = [e for e in logs if e["event"] == "notification_targets_missing"]
    assert (line["log_level"], line["channels"], line["missing"]) == ("warning", ["sms"], 2)
    assert "@" not in repr(logs)
    assert [r.channel for r in deliveries.records()] == ["email", "email"]


async def test_mvp_288_no_target_at_all_is_still_a_failure_with_its_reason() -> None:
    result = await _send(_service(), [ChannelType.SMS])
    assert (result.status, result.failed_deliveries, result.error_message) == (
        NotificationStatus.FAILED, 1, "No valid delivery targets found")


def test_mvp_288_api_rejects_the_webhook_channel() -> None:
    from fastapi import HTTPException

    from src import api
    with pytest.raises(HTTPException) as exc:
        api._parse_channel_type("webhook")
    assert (exc.value.status_code, exc.value.detail) == (400, "Unsupported channel type: webhook")


def test_mvp_288_webhook_is_not_offered_as_a_valid_channel() -> None:
    from fastapi import HTTPException

    from src import api
    with pytest.raises(HTTPException) as exc:
        api._parse_channel_type("pigeon")
    assert "email" in exc.value.detail and "webhook" not in exc.value.detail


def test_mvp_289_api_has_no_stub_auth_fallback() -> None:
    tree = ast.parse(API.read_text(encoding="utf-8"))
    names = {n.name for n in ast.walk(tree) if isinstance(n, ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef)}
    assert not names & {"_StubRole", "_StubPermission"} and "solace_security not installed" not in API.read_text(
        encoding="utf-8")


@pytest.mark.parametrize("env", ["staging", "production"])
def test_mvp_291_push_cannot_be_enabled_in_strict(monkeypatch, env) -> None:
    monkeypatch.setenv("PUSH_ENABLED", "true")
    with pytest.raises(StartupDependencyError) as exc:
        main._create_notification_service(main.NotificationServiceSettings.load(), environment=env)
    assert exc.value.component == "push_channel"


def test_mvp_291_the_bare_environment_alone_makes_push_refused(monkeypatch) -> None:
    monkeypatch.setenv("PUSH_ENABLED", "true")
    monkeypatch.setenv("ENVIRONMENT", "production")
    with pytest.raises(StartupDependencyError) as exc:
        main._create_notification_service(main.NotificationServiceSettings.load(), environment="development")
    assert exc.value.component == "push_channel"


def test_mvp_291_push_is_not_registered_outside_strict(monkeypatch) -> None:
    monkeypatch.setenv("PUSH_ENABLED", "true")
    with structlog.testing.capture_logs() as logs:
        service = main._create_notification_service(main.NotificationServiceSettings.load(), environment="development")
    assert ChannelType.PUSH not in service.get_available_channels()
    assert service.channel_registry.get_channel(ChannelType.PUSH) is None
    assert [e["log_level"] for e in logs if e["event"] == "push_channel_not_supported"] == ["warning"]


@pytest.mark.parametrize("template", [TemplateType.CLINICIAN_ALERT, TemplateType.RISK_ALERT])
async def test_an_alert_that_can_name_a_patient_is_refused_as_an_sms(template: TemplateType) -> None:
    requests: list[httpx.Request] = []

    def _provider(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(201, json={"sid": "SM-synthetic"})

    channel = SMSChannel(SMSConfig(provider_url="https://sms.test.invalid", account_sid="AC-synthetic",
                                   auth_token="synthetic", from_number="+15550100000", max_retries=0))
    channel._client = httpx.AsyncClient(transport=httpx.MockTransport(_provider))
    result = await channel.send("+15550100123", "Taylor subject", "Taylor body", None,
                                {"template_type": template.value})
    assert (result.success, result.error_message, requests) == (False, "SMSContentRefused", [])


def test_the_sms_series_of_the_delivery_alert_exist_from_import() -> None:
    """In a fresh process: any test that counts one would create the series here."""
    code = (
        "import sys\n"
        f"sys.path[:0] = [{str(SERVICE)!r}, {str(ROOT / 'src')!r}]\n"
        "from prometheus_client import REGISTRY\n"
        "import src.domain.alert_metrics\n"
        "print([REGISTRY.get_sample_value('solace_crisis_alert_delivery_total', {'outcome': o, 'channel': 'sms'})\n"
        "       for o in ('delivered', 'failed', 'fallback_delivered')])\n")
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=120)  # noqa: S603
    assert done.returncode == 0, done.stderr[-2000:]
    assert done.stdout.strip().splitlines()[-1] == "[0.0, 0.0, 0.0]"


def test_the_runbook_says_that_a_failed_sms_alone_leaves_the_mail_open() -> None:
    doc = (ROOT / "docs/runbooks/alerting.md").read_text(encoding="utf-8")
    section = doc.split("## CrisisAlertDeliveryFailed", 1)[1].split("\n## ", 1)[0]
    assert "If only the channel `sms` fails, the mail may have arrived" in section
