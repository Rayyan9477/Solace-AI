"""MVP-153: notification health signals reflect the channels the service really holds.

The email channel's health is its configured status (no SMTP probe), so these signals say that the
channel is configured, never that the relay answers.
"""
from __future__ import annotations

from collections.abc import Iterator

import pytest
from fastapi.testclient import TestClient

from solace_security.auth import TokenType
from solace_security.middleware import AuthenticatedUser, get_current_user
import src.main as main


@pytest.fixture(autouse=True)
def _no_events(monkeypatch) -> Iterator[None]:
    monkeypatch.setenv("EVENTS_ENABLED", "false")
    yield
    main.app.dependency_overrides.clear()


def _as_admin() -> None:
    main.app.dependency_overrides[get_current_user] = lambda: AuthenticatedUser(
        user_id="00000000-0000-4000-8000-000000000001", token_type=TokenType.ACCESS, roles=["admin"], permissions=[],
        mfa=True)


def test_mvp_153_health_reflects_the_real_email_channel() -> None:
    with TestClient(main.app) as client:
        body = client.get("/api/v1/notifications/health").json()
    assert body["status"] == "healthy" and body["channels"] == {"email": True}


def test_mvp_153_channels_lists_what_is_registered() -> None:
    _as_admin()
    with TestClient(main.app) as client:
        assert client.get("/api/v1/notifications/channels").json() == [
            {"channel_type": "email", "status": "active", "is_available": True}]


def test_mvp_153_ready_reports_the_channel_check() -> None:
    with TestClient(main.app) as client:
        check = client.get("/ready").json()["checks"]["channels"]
    assert (check["ok"], check["critical"], check["detail"]) == (True, False, "email")


def test_mvp_153_without_an_email_channel_nothing_reads_as_healthy(monkeypatch) -> None:
    monkeypatch.setattr(main.SETTINGS.email, "enabled", False)
    _as_admin()
    with TestClient(main.app) as client:
        health = client.get("/api/v1/notifications/health").json()
        channels = client.get("/api/v1/notifications/channels").json()
        check = client.get("/ready").json()["checks"]["channels"]
    assert (health["status"], health["channels"], channels) == ("unhealthy", {}, [])
    assert (check["ok"], check["critical"], check["detail"]) == (False, False, "email unavailable")


def test_mvp_153_another_channel_does_not_stand_in_for_email(monkeypatch) -> None:
    monkeypatch.setattr(main.SETTINGS.email, "enabled", False)
    monkeypatch.setattr(main.SETTINGS.sms, "enabled", True)
    with TestClient(main.app) as client:
        check = client.get("/ready").json()["checks"]["channels"]
    assert (check["ok"], check["detail"]) == (False, "email unavailable")


def test_mvp_153_a_registered_but_unavailable_email_channel_is_not_ready() -> None:
    from src.domain.channels import EmailChannel, EmailConfig

    with TestClient(main.app) as client:
        registry = main.app.state.notification_service.channel_registry
        registry.register_channel(EmailChannel(EmailConfig(enabled=False, smtp_host="smtp.test.invalid")))
        health = client.get("/api/v1/notifications/health").json()
        check = client.get("/ready").json()["checks"]["channels"]
    assert (health["status"], health["channels"]) == ("unhealthy", {"email": False})
    assert (check["ok"], check["detail"]) == (False, "email unavailable")
