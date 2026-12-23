"""MVP-011 + review focus 5: strict boots refuse placeholder or partial alert configuration."""
from __future__ import annotations

import pytest
from pydantic import ValidationError
from structlog.testing import capture_logs

from solace_infrastructure.runtime import StartupDependencyError
from src.domain import alert_settings
from src.domain.alert_settings import AlertSettings

STRICT_OK = {"SERVICE_USER_SERVICE_URL": "http://user-service:8001",
             "NOTIFICATION_FALLBACK_ONCALL_EMAIL": "fallback-oncall@clinic.example",
             "NOTIFICATION_ACK_BASE_URL": "https://api.clinic.example"}


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch) -> None:
    for name in ("NOTIFICATION_USER_SERVICE_URL", "NOTIFICATION_ALERT_COALESCE_SECONDS",
                 "NOTIFICATION_REPAGE_AFTER_SECONDS", "NOTIFICATION_MAX_REPAGES"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("ENVIRONMENT", "test")


def _env(monkeypatch, **override) -> None:
    for name, value in {**STRICT_OK, **override}.items():
        monkeypatch.setenv(name, value)


def test_mvp_011_peer_url_and_if09_defaults(monkeypatch) -> None:
    _env(monkeypatch)
    s = AlertSettings()
    assert s.user_service_url == "http://user-service:8001"
    assert (s.alert_coalesce_seconds, s.repage_after_seconds, s.max_repages) == (900, 900, 3)
    s.validate_for("production")


def test_mvp_011_the_legacy_peer_url_is_only_a_fallback(monkeypatch) -> None:
    monkeypatch.delenv("SERVICE_USER_SERVICE_URL", raising=False)
    assert AlertSettings().user_service_url == "http://localhost:8001"
    monkeypatch.setenv("NOTIFICATION_USER_SERVICE_URL", "http://legacy-user:8001")
    assert AlertSettings().user_service_url == "http://legacy-user:8001"
    monkeypatch.setenv("SERVICE_USER_SERVICE_URL", "http://user-service:8001")
    assert AlertSettings().user_service_url == "http://user-service:8001"
    assert AlertSettings(user_service_url="http://by-name:8001").user_service_url == "http://by-name:8001"


@pytest.mark.parametrize("name,value", [
    ("NOTIFICATION_ALERT_COALESCE_SECONDS", "59"), ("NOTIFICATION_REPAGE_AFTER_SECONDS", "9"),
    ("NOTIFICATION_MAX_REPAGES", "-1"), ("NOTIFICATION_MAX_REPAGES", "11")])
def test_mvp_011_timing_settings_are_bounded(monkeypatch, name, value) -> None:
    monkeypatch.setenv(name, value)
    with pytest.raises(ValidationError):
        AlertSettings()


@pytest.mark.parametrize("coalesce,repage,repages", [("60", "10", "0"), ("60", "10", "10")])
def test_mvp_011_timing_settings_accept_their_bounds(monkeypatch, coalesce, repage, repages) -> None:
    _env(monkeypatch, NOTIFICATION_ALERT_COALESCE_SECONDS=coalesce, NOTIFICATION_REPAGE_AFTER_SECONDS=repage,
         NOTIFICATION_MAX_REPAGES=repages)
    s = AlertSettings()
    assert (s.alert_coalesce_seconds, s.repage_after_seconds, s.max_repages) == (60, 10, int(repages))


@pytest.mark.parametrize("env", ["staging", "production"])
@pytest.mark.parametrize("name,value", [
    ("NOTIFICATION_FALLBACK_ONCALL_EMAIL", ""), ("NOTIFICATION_FALLBACK_ONCALL_EMAIL", "oncall@solace-ai.com"),
    ("NOTIFICATION_FALLBACK_ONCALL_EMAIL", "OnCall@Solace-AI.com"),
    ("NOTIFICATION_FALLBACK_ONCALL_EMAIL", "fallback-oncall@localhost.invalid"),
    ("NOTIFICATION_FALLBACK_ONCALL_EMAIL", "fallback-oncall@LocalHost.Invalid"),
    ("NOTIFICATION_FALLBACK_ONCALL_EMAIL", "oncall-team"), ("NOTIFICATION_FALLBACK_ONCALL_EMAIL", "ops@localhost"),
    ("NOTIFICATION_FALLBACK_ONCALL_EMAIL", "a@clinic.example,b@clinic.example"),
    ("NOTIFICATION_FALLBACK_ONCALL_EMAIL", "a@clinic.example\nBcc: b@clinic.example"),
    # the email channel refuses these, so the mailbox could never be paged
    ("NOTIFICATION_FALLBACK_ONCALL_EMAIL", "oncall@clinic.x"), ("NOTIFICATION_FALLBACK_ONCALL_EMAIL", "oncall@clinic.c0m"),
    ("NOTIFICATION_FALLBACK_ONCALL_EMAIL", "o" * 250 + "@clinic.test"),
    # documentation and local domains
    ("NOTIFICATION_FALLBACK_ONCALL_EMAIL", "oncall@example.com"), ("NOTIFICATION_FALLBACK_ONCALL_EMAIL", "oncall@Mail.Example.ORG"),
    ("NOTIFICATION_FALLBACK_ONCALL_EMAIL", "oncall@localhost.localdomain"),
    ("NOTIFICATION_FALLBACK_ONCALL_EMAIL", "oncall@mail.localhost"),
    ("NOTIFICATION_ACK_BASE_URL", "http://localhost:8003"), ("NOTIFICATION_ACK_BASE_URL", "api.clinic.example"),
    ("NOTIFICATION_ACK_BASE_URL", "http://api.localhost:8088"), ("NOTIFICATION_ACK_BASE_URL", "http://127.0.0.1:8003"),
    ("NOTIFICATION_ACK_BASE_URL", "http://[::1]:8003"), ("NOTIFICATION_ACK_BASE_URL", "http://0.0.0.0:8003"),
    ("NOTIFICATION_ACK_BASE_URL", "http://[::ffff:127.0.0.1]"), ("NOTIFICATION_ACK_BASE_URL", "https://"),
    ("NOTIFICATION_ACK_BASE_URL", ""), ("NOTIFICATION_ACK_BASE_URL", "ftp://api.clinic.example"),
    ("NOTIFICATION_ACK_BASE_URL", "https://api.clinic.example:port"),
    ("NOTIFICATION_ACK_BASE_URL", "https://api.clinic.example?x=1"),
    ("NOTIFICATION_ACK_BASE_URL", "https://api.clinic.example/#ack"),
    ("NOTIFICATION_ACK_BASE_URL", "https://u:p@api.clinic.example"),
    # a trailing dot names the same host; urlsplit accepts whitespace and control characters
    ("NOTIFICATION_ACK_BASE_URL", "http://localhost.:8003"),
    ("NOTIFICATION_ACK_BASE_URL", "http://api.localhost.:8088"),
    ("NOTIFICATION_ACK_BASE_URL", "http://127.0.0.1.:8003"),
    ("NOTIFICATION_ACK_BASE_URL", "https://api.clinic\n.example"),
    ("NOTIFICATION_ACK_BASE_URL", "https://api.clinic .example"),
    ("NOTIFICATION_ACK_BASE_URL", "https://api.clinic.example\x01"),
    ("NOTIFICATION_ACK_BASE_URL", "https://api.clinic.example\x7f"),
    ("SERVICE_USER_SERVICE_URL", "http://localhost.:8001"), ("SERVICE_USER_SERVICE_URL", "http://user-service:8001\n"),
    ("SERVICE_USER_SERVICE_URL", "http://localhost:8001"), ("SERVICE_USER_SERVICE_URL", "http://user.localhost:8001"),
    ("SERVICE_USER_SERVICE_URL", "http://127.0.0.2:8001"), ("SERVICE_USER_SERVICE_URL", "user-service:8001"),
    ("SERVICE_USER_SERVICE_URL", "")])
def test_review_focus_5_strict_rejects_partial_alert_config(monkeypatch, env, name, value) -> None:
    _env(monkeypatch, **{name: value})
    with pytest.raises(StartupDependencyError) as exc:
        AlertSettings().validate_for(env)
    assert exc.value.component == "notification_settings" and name in str(exc.value)
    assert not value or value not in str(exc.value)
    assert not [other for other in STRICT_OK if other != name and other in str(exc.value)]


def test_review_focus_5_strict_names_every_broken_variable_at_once(monkeypatch) -> None:
    for name in STRICT_OK:
        monkeypatch.delenv(name, raising=False)
    with pytest.raises(StartupDependencyError) as exc:
        AlertSettings().validate_for("production")
    assert all(name in str(exc.value) for name in STRICT_OK)


def test_review_focus_5_a_strict_bare_environment_cannot_be_switched_off(monkeypatch) -> None:
    _env(monkeypatch, NOTIFICATION_FALLBACK_ONCALL_EMAIL="", ENVIRONMENT="production")
    for own in ("development", ""):
        with pytest.raises(StartupDependencyError):
            AlertSettings().validate_for(own)


def test_strict_accepts_the_e2e_overlay_values(monkeypatch) -> None:
    """docker-compose.test.yml boots a strict stack with these values (plain http, .invalid names)."""
    _env(monkeypatch, NOTIFICATION_FALLBACK_ONCALL_EMAIL="fallback-oncall@test.invalid",
         NOTIFICATION_ACK_BASE_URL="http://api.e2e.invalid")
    AlertSettings().validate_for("staging")


@pytest.mark.parametrize("address", ["fallback-oncall@clinic.example.invalid", "oncall@myexample.com", "oncall@example-clinic.org"])
def test_strict_accepts_reserved_invalid_names_and_lookalikes_of_example(monkeypatch, address) -> None:
    """The strict E2E profile and the env contract's own examples use ``.invalid`` names."""
    _env(monkeypatch, NOTIFICATION_FALLBACK_ONCALL_EMAIL=address)
    AlertSettings().validate_for("production")


def test_non_strict_tolerates_dev_defaults(monkeypatch) -> None:
    for name in STRICT_OK:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(alert_settings, "logger", alert_settings.structlog.get_logger("alert-settings-test"))
    with capture_logs() as logs:
        AlertSettings().validate_for("development")
    assert logs == [{"event": "alert_settings_incomplete", "log_level": "warning",
                     "variables": ["NOTIFICATION_FALLBACK_ONCALL_EMAIL", "NOTIFICATION_ACK_BASE_URL",
                                   "SERVICE_USER_SERVICE_URL"]}]


def test_non_strict_with_complete_settings_logs_nothing(monkeypatch) -> None:
    _env(monkeypatch)
    monkeypatch.setattr(alert_settings, "logger", alert_settings.structlog.get_logger("alert-settings-test"))
    with capture_logs() as logs:
        AlertSettings().validate_for("test")
    assert logs == []
