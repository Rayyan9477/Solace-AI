"""MVP-290/292/154/064 and IF-09: alert text is plain and complete; mail carries Date/Message-ID; attempts are bounded."""
from __future__ import annotations

import asyncio
import email.utils
import re
import time
from contextlib import asynccontextmanager

import pytest

from solace_infrastructure.runtime import StartupDependencyError
from src.domain import channels
from src.domain.channels import ChannelRegistry, ChannelType, EmailChannel, EmailConfig, _validate_email_address
from src.domain.service import NotificationService
from src.domain.templates import TemplateRegistry, TemplateType
import src.main as main

ACK = "https://api.example.test/api/v1/notifications/crisis-alerts/ack/tok"
VARS = dict(level="CRITICAL", categories="suicidal_ideation, means_access", sources="orchestrator-service, safety-service",
            detected_at="2026-10-19T08:15:00Z", alert_id="3f2a9c1e-0000-4000-8000-000000000001", alert_ref="3f2a9c1e",
            ack_url=ACK, patient_line="Not shared (no crisis-contact consent)")


def test_if09_crisis_subject_and_body() -> None:
    r = TemplateRegistry().render_template(TemplateType.CRISIS_ALERT, VARS)
    assert r.subject == "[Solace CRISIS CRITICAL] action required - ref 3f2a9c1e"
    for part in ("CRITICAL", "suicidal_ideation, means_access", "orchestrator-service", "2026-10-19T08:15:00Z",
                 "3f2a9c1e-0000-4000-8000-000000000001", ACK):
        assert part in r.body
    assert r.html_body is None


def test_mvp_290_plain_text_is_not_html_escaped_but_html_still_is() -> None:
    r = TemplateRegistry().render_template(TemplateType.CRISIS_ALERT, dict(VARS, patient_line="O'Brien & Co <+15555550100>"))
    assert "Patient: O'Brien & Co <+15555550100>" in r.body and "&#39;" not in r.body and "&amp;" not in r.body
    v = TemplateRegistry().render_template(TemplateType.EMAIL_VERIFICATION, {
        "display_name": "O'Brien", "verification_link": "https://app.test/v?token=a&user=b", "expiry_hours": 24})
    assert "token=a&user=b" in v.body and "O'Brien" in v.body and "&amp;" in v.html_body


def test_ws08_password_reset_template_keeps_its_contract() -> None:
    # WS-08 request R-15: WS-08.18's PasswordResetMailer posts exactly these variables
    registry = TemplateRegistry()
    link = "https://app.test/reset-password?token=Ab_9-x"
    r = registry.render_template(TemplateType.PASSWORD_RESET,
                                 {"display_name": "O'Brien", "reset_link": link, "expiry_minutes": 30})
    assert r.subject == "Reset your Solace-AI password"
    assert link in r.body and "O'Brien" in r.body and "30 minutes" in r.body and "&#39;" not in r.body
    assert "O&#39;Brien" in r.html_body
    assert registry.get_template(TemplateType.PASSWORD_RESET).required_variables == [
        "display_name", "reset_link", "expiry_minutes"]


def test_mvp_217_account_exists_template_tells_the_owner_and_nothing_else() -> None:
    # WS-08.7: UserService.send_account_exists_email posts exactly these variables, by this name
    registry = TemplateRegistry()
    kind = TemplateType("account_exists")
    link = "https://app.test/login?a=1&b=2"
    r = registry.render_template(kind, {"display_name": "O'Brien", "login_link": link})
    assert registry.get_template(kind).required_variables == ["display_name", "login_link"]
    assert r.subject == "You already have a Solace-AI account"
    assert link in r.body and "Hi O'Brien," in r.body and "&#39;" not in r.body
    assert "O&#39;Brien" in r.html_body and 'href="https://app.test/login?a=1&amp;b=2"' in r.html_body
    for text in (r.body, r.html_body):
        assert "nothing has changed" in text and "ignore this email" in text


def test_mvp_217_a_name_cannot_put_markup_in_the_account_exists_mail() -> None:
    r = TemplateRegistry().render_template(
        TemplateType("account_exists"), {"display_name": '<a href="https://evil.test">x</a>', "login_link": "https://app.test/login"})
    assert "<a href=\"https://evil.test\">" not in r.html_body and r.html_body.count("<a ") == 1


class _SMTP:
    sent: list = []
    kwargs: dict = {}
    def __init__(self, **kwargs): _SMTP.kwargs = kwargs
    async def __aenter__(self): return self
    async def __aexit__(self, *exc): return False
    async def login(self, *a): return None
    async def send_message(self, message):
        _SMTP.sent.append(message); return ({}, "250 OK")


@pytest.mark.parametrize("mode,use_tls,start_tls", [("starttls", False, True), ("tls", True, False), ("none", False, False)])
async def test_mvp_292_mail_has_date_and_message_id_and_honours_tls_mode(monkeypatch, mode, use_tls, start_tls) -> None:
    monkeypatch.setattr(channels.aiosmtplib, "SMTP", _SMTP)
    _SMTP.sent.clear()
    channel = EmailChannel(EmailConfig(smtp_host="mail.test", from_email="alerts@solace.test", tls_mode=mode))
    assert (await channel.send("clin-a@test.invalid", "s", "b")).success
    message = _SMTP.sent[0]
    assert email.utils.parsedate_to_datetime(message["Date"]).tzinfo is not None
    assert re.fullmatch(r"<[^@>]+@solace\.test>", message["Message-ID"])
    assert (_SMTP.kwargs["use_tls"], _SMTP.kwargs["start_tls"], "tls_context" in _SMTP.kwargs) == (use_tls, start_tls, False)


@pytest.mark.parametrize("error", [OSError, TimeoutError, channels.aiosmtplib.SMTPServerDisconnected])
@pytest.mark.parametrize("accepted", [True, False])
async def test_mvp_154_an_error_while_leaving_the_relay_fails_only_mail_it_never_accepted(monkeypatch, error, accepted) -> None:
    class _BrokenExit(_SMTP):
        async def __aexit__(self, *exc): raise error("synthetic")
        async def send_message(self, message):
            result = await super().send_message(message)
            if not accepted:
                raise ValueError("synthetic")
            return result

    monkeypatch.setattr(channels.aiosmtplib, "SMTP", _BrokenExit)
    _SMTP.sent.clear()
    channel = EmailChannel(EmailConfig(from_email="alerts@solace.test", max_retries=1, retry_delay_seconds=0.1))
    result = await channel.send("clin-a@test.invalid", "s", "b")
    assert result.success is accepted
    assert len(_SMTP.sent) == (1 if accepted else 2)  # an accepted page is never sent again


@pytest.mark.parametrize("address,ok", [("o'brien@clinic.org", True), ("first.last+tag@clinic.org", True),
                                         ("a b@clinic.org", False), ("x@y", False), ("", False)])
def test_mvp_064_rfc5322_addresses_are_accepted(address, ok) -> None:
    assert _validate_email_address(address) is ok


async def test_mvp_154_deliver_one_is_one_bounded_attempt() -> None:
    calls = {"n": 0}
    class _Hanging(EmailChannel):
        async def _deliver(self, *a, **k):
            calls["n"] += 1
            await asyncio.sleep(60)
    registry = ChannelRegistry(); registry.register_channel(_Hanging(EmailConfig(max_retries=3)))
    service = NotificationService(TemplateRegistry(), registry)
    rendered = service.render(TemplateType.CRISIS_ALERT, VARS)
    t0 = time.monotonic()
    result = await service.deliver_one(ChannelType.EMAIL, "clin-a@test.invalid", rendered, timeout_seconds=0.2)
    assert (result.success, result.error_message, calls["n"]) == (False, "TimeoutError", 1)
    assert time.monotonic() - t0 < 1.0


@pytest.mark.parametrize("env", ["staging", "production"])
@pytest.mark.parametrize("override", [{"EMAIL_SMTP_TLS_MODE": "none"}, {"EMAIL_ENABLED": "false"}])
def test_review_focus_5_strict_refuses_plaintext_or_disabled_email(monkeypatch, env, override) -> None:
    for name, value in override.items():
        monkeypatch.setenv(name, value)
    with pytest.raises(StartupDependencyError) as exc:
        main._create_notification_service(main.NotificationServiceSettings.load(), environment=env)
    assert exc.value.component == "email_channel"


# --- beyond the brief: C-5 strict settings, real-socket bounds, address-free logs and tokens ---------------------


VALID_STRICT = {"EMAIL_ENABLED": "true", "EMAIL_SMTP_TLS_MODE": "starttls", "EMAIL_SMTP_HOST": "relay.clinic.test",
                "EMAIL_FROM_EMAIL": "alerts@clinic.test"}


def _create(monkeypatch, environment: str, **override: str) -> NotificationService:
    for name, value in {**VALID_STRICT, **override}.items():
        monkeypatch.setenv(name, value)
    return main._create_notification_service(main.NotificationServiceSettings.load(), environment=environment)


@pytest.mark.parametrize("mode", ["starttls", "tls"])
@pytest.mark.parametrize("env", ["staging", "production"])
def test_c5_strict_accepts_an_encrypted_relay_with_a_sender(monkeypatch, env, mode) -> None:
    channel = _create(monkeypatch, env, EMAIL_SMTP_TLS_MODE=mode).channel_registry.get_channel(ChannelType.EMAIL)
    assert channel.is_available and channel._email_config.tls_mode == mode
    assert channel._email_config.timeout_seconds == 10


@pytest.mark.parametrize("override,named", [
    ({"EMAIL_ENABLED": "false"}, "EMAIL_ENABLED"),
    ({"EMAIL_SMTP_TLS_MODE": "none"}, "EMAIL_SMTP_TLS_MODE"),
    ({"EMAIL_FROM_EMAIL": ""}, "EMAIL_FROM_EMAIL"),
    ({"EMAIL_FROM_EMAIL": "not-an-address"}, "EMAIL_FROM_EMAIL"),
    ({"EMAIL_SMTP_HOST": " "}, "EMAIL_SMTP_HOST"),
    ({"EMAIL_SMTP_HOST": "LocalHost"}, "EMAIL_SMTP_HOST"),
    ({"EMAIL_SMTP_HOST": "127.0.0.1"}, "EMAIL_SMTP_HOST"),
    ({"EMAIL_SMTP_HOST": "::1"}, "EMAIL_SMTP_HOST"),
    ({"EMAIL_SMTP_HOST": "mailhog"}, "EMAIL_SMTP_HOST"),
    ({"EMAIL_SMTP_HOST": "MailHog.internal."}, "EMAIL_SMTP_HOST"),
    ({"EMAIL_FROM_EMAIL": "alerts@localhost.invalid"}, "EMAIL_FROM_EMAIL"),
    ({"EMAIL_FROM_EMAIL": "alerts@mail.localhost"}, "EMAIL_FROM_EMAIL"),
    ({"EMAIL_FROM_EMAIL": "alerts@example.com"}, "EMAIL_FROM_EMAIL"),
    ({"EMAIL_FROM_EMAIL": "alerts@mail.example.net"}, "EMAIL_FROM_EMAIL"),
])
def test_c5_each_unsafe_email_setting_alone_is_refused_in_strict_only(monkeypatch, override, named) -> None:
    with pytest.raises(StartupDependencyError) as exc:
        _create(monkeypatch, "production", **override)
    assert exc.value.component == "email_channel" and exc.value.reason.startswith(named)
    for value in override.values():
        assert not value.strip() or value in ("none", "false") or value not in exc.value.reason
    assert _create(monkeypatch, "development", **override) is not None


def test_c5_strict_accepts_the_strict_e2e_relay_and_sender(monkeypatch) -> None:
    """docker-compose.test.yml pages through mailpit, and the env contract's example sender ends in ``.invalid``."""
    assert _create(monkeypatch, "production", EMAIL_SMTP_HOST="mailpit", EMAIL_FROM_EMAIL="alerts@solace.example.invalid") is not None


SMS_ACCOUNT = {"SMS_ACCOUNT_SID": "AC-synthetic", "SMS_AUTH_TOKEN": "synthetic-token", "SMS_FROM_NUMBER": "+15555550100"}


@pytest.mark.parametrize("missing", list(SMS_ACCOUNT))
def test_c5_sms_without_its_account_settings_is_refused_in_strict_only(monkeypatch, missing) -> None:
    sms = {"SMS_ENABLED": "true", **SMS_ACCOUNT, missing: " "}
    with pytest.raises(StartupDependencyError) as exc:
        _create(monkeypatch, "staging", **sms)
    assert exc.value.component == "sms_channel" and missing in exc.value.reason
    assert not [name for name in SMS_ACCOUNT if name != missing and name in exc.value.reason]
    assert "synthetic" not in str(exc.value)
    assert _create(monkeypatch, "development", **sms) is not None


@pytest.mark.parametrize("url", ["http://sms.test.invalid/2010-04-01", "https://", "sms.test.invalid", " "])
def test_c5_an_sms_provider_without_https_is_refused_in_strict_only(monkeypatch, url) -> None:
    """The account token goes to this address."""
    sms = {"SMS_ENABLED": "true", **SMS_ACCOUNT, "SMS_PROVIDER_URL": url}
    for environment in ("staging", "production"):
        with pytest.raises(StartupDependencyError) as exc:
            _create(monkeypatch, environment, **sms)
        assert exc.value.component == "sms_channel" and "SMS_PROVIDER_URL" in exc.value.reason
        assert "test.invalid" not in exc.value.reason and "synthetic" not in exc.value.reason
    assert _create(monkeypatch, "development", **sms) is not None
    assert _create(monkeypatch, "production", **{**sms, "SMS_ENABLED": "false"}) is not None


@pytest.mark.parametrize("sms", [{"SMS_ENABLED": "true", **SMS_ACCOUNT}, {"SMS_ENABLED": "false"}])
def test_c5_strict_accepts_sms_with_its_account_settings_or_switched_off(monkeypatch, sms) -> None:
    channel = _create(monkeypatch, "production", **sms).channel_registry.get_channel(ChannelType.SMS)
    assert (channel is not None) == (sms["SMS_ENABLED"] == "true")


def test_c5_a_strict_bare_environment_cannot_be_relaxed_by_the_service_environment(monkeypatch) -> None:
    monkeypatch.setenv("ENVIRONMENT", "production")
    with pytest.raises(StartupDependencyError):
        _create(monkeypatch, "development", EMAIL_SMTP_TLS_MODE="none")


@pytest.mark.parametrize("mode", ["", "STARTTLS ", "opportunistic", "ssl"])
def test_c5_only_the_three_tls_modes_are_accepted(monkeypatch, mode) -> None:
    monkeypatch.setenv("EMAIL_SMTP_TLS_MODE", mode)
    with pytest.raises(ValueError):
        main.EmailConfig(_env_file=None)


def test_c5_the_tls_mode_defaults_to_starttls(monkeypatch) -> None:
    monkeypatch.delenv("EMAIL_SMTP_TLS_MODE", raising=False)
    assert main.EmailConfig(_env_file=None).smtp_tls_mode == "starttls"


@asynccontextmanager
async def _relay(*, hang_on: str = ""):
    """A plaintext SMTP server on a free port that stops answering at ``hang_on``; yields (port, accepted, reached)."""
    accepted: list[bytes] = []
    reached = asyncio.Event()

    async def _serve(reader, writer) -> None:
        async def _reply(step: str, line: bytes) -> None:
            if step == hang_on:
                reached.set()
                await asyncio.sleep(60)
            writer.write(line + b"\r\n")
            await writer.drain()

        try:
            await _reply("CONNECT", b"220 fake")
            while line := await reader.readline():
                verb = line[:4].upper()
                if verb == b"DATA":
                    await _reply("GO", b"354 go")
                    data = await reader.readuntil(b"\r\n.\r\n")
                    if hang_on != "DATA":
                        accepted.append(data)
                    await _reply("DATA", b"250 queued")
                elif verb == b"QUIT":
                    await _reply("QUIT", b"221 bye")
                    return
                else:
                    await _reply(verb.decode(), b"250 ok")
        except (ConnectionError, asyncio.IncompleteReadError):
            pass
        finally:
            writer.close()

    tasks: set[asyncio.Task] = set()
    server = await asyncio.start_server(lambda r, w: tasks.add(asyncio.ensure_future(_serve(r, w))), "127.0.0.1", 0)
    try:
        yield server.sockets[0].getsockname()[1], accepted, reached
    finally:
        server.close()
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)


def _service_on(port: int, **config) -> NotificationService:
    registry = ChannelRegistry()
    registry.register_channel(EmailChannel(EmailConfig(
        smtp_host="127.0.0.1", smtp_port=port, tls_mode="none", from_email="alerts@solace.test", timeout_seconds=4, **config)))
    return NotificationService(TemplateRegistry(), registry)


async def _deliver(service: NotificationService, timeout_seconds: float, target: str = "clin-a@test.invalid"):
    rendered = service.render(TemplateType.CRISIS_ALERT, VARS)
    started = time.monotonic()
    result = await service.deliver_one(ChannelType.EMAIL, target, rendered, timeout_seconds=timeout_seconds)
    return result, time.monotonic() - started


@pytest.mark.parametrize("step", ["CONNECT", "EHLO", "MAIL", "DATA"])
async def test_mvp_154_a_relay_that_hangs_cannot_outlast_the_attempt(step) -> None:
    async with _relay(hang_on=step) as (port, accepted, reached):
        result, elapsed = await _deliver(_service_on(port), 0.5)
    assert reached.is_set() and accepted == []
    assert (result.success, result.error_message) == (False, "TimeoutError") and elapsed < 1.0


@pytest.mark.parametrize("timeout_seconds", [3.0, 0.3])   # 0.3: the attempt expires while the goodbye is pending
async def test_mvp_154_mail_the_relay_accepted_is_delivered_even_if_quit_hangs(timeout_seconds) -> None:
    async with _relay(hang_on="QUIT") as (port, accepted, reached):
        result, elapsed = await _deliver(_service_on(port), timeout_seconds)
    assert reached.is_set() and len(accepted) == 1
    assert result.success and result.error_message is None and elapsed < 1.0


@pytest.mark.parametrize("step", ["DATA", "QUIT"])
async def test_mvp_154_an_outer_cancel_is_never_swallowed(step) -> None:
    async with _relay(hang_on=step) as (port, _, reached):
        task = asyncio.create_task(_deliver(_service_on(port), 3.0))
        await asyncio.wait_for(reached.wait(), 3.0)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(task, 1.0)


async def test_c5_starttls_mode_never_falls_back_to_plaintext() -> None:
    async with _relay() as (port, accepted, _):            # this relay does not offer STARTTLS
        service = _service_on(port)
        service.channel_registry.get_channel(ChannelType.EMAIL)._email_config.tls_mode = "starttls"
        result, _ = await _deliver(service, 2.0)
    assert (result.success, result.error_message, accepted) == (False, "SMTPException", [])


async def test_mvp_154_failures_name_the_cause_and_never_the_recipient(monkeypatch) -> None:
    class _Recorder:
        def __init__(self) -> None: self.lines: list[tuple[str, dict]] = []
        def __getattr__(self, level): return lambda event, **fields: self.lines.append((event, fields))
    recorder = _Recorder()
    monkeypatch.setattr(channels, "logger", recorder)
    async with _relay() as (port, _, _):
        service = _service_on(port, max_retries=1, retry_delay_seconds=0.1)
        assert (await _deliver(service, 2.0))[0].success
    refused, _ = await _deliver(service, 2.0)              # nothing listens on the port any more
    assert (refused.success, refused.error_message) == (False, "SMTPConnectError")
    retried = await service.channel_registry.get_channel(ChannelType.EMAIL).send("clin-a@test.invalid", "s", "b")
    assert retried.error_message == "SMTPConnectError"
    lines = [line for line in recorder.lines if line[0].startswith("notification_deliver")]
    assert lines == [("notification_delivered", {"channel": "email", "attempt": 1})] + [
        ("notification_delivery_failed", {"channel": "email", "attempt": n, "error_type": "SMTPConnectError"}) for n in (1, 1, 2)]


async def test_mvp_154_a_missing_or_disabled_channel_is_a_failed_result_with_a_fixed_token() -> None:
    registry = ChannelRegistry()
    service = NotificationService(TemplateRegistry(), registry)
    assert service.channel_registry is registry
    result, _ = await _deliver(service, 1.0)
    assert (result.success, result.error_message) == (False, "ChannelNotConfigured")
    registry.register_channel(EmailChannel(EmailConfig(enabled=False)))
    result, _ = await _deliver(service, 1.0)
    assert (result.success, result.error_message) == (False, "ChannelUnavailable")


async def test_mvp_154_deliver_one_turns_any_channel_error_into_a_failed_result() -> None:
    class _Broken(EmailChannel):
        async def send(self, *a, **k): raise KeyError("clin-a@test.invalid")
    registry = ChannelRegistry(); registry.register_channel(_Broken(EmailConfig()))
    result, _ = await _deliver(NotificationService(TemplateRegistry(), registry), 1.0)
    assert (result.success, result.error_message) == (False, "KeyError")


async def test_mvp_154_a_batch_delivery_exception_is_logged_by_class_name_only(monkeypatch) -> None:
    from src.domain import service as service_module
    from src.domain.service import NotificationRecipient, NotificationRequest

    class _Broken(EmailChannel):
        async def send(self, *a, **k): raise KeyError("clin-a@test.invalid")
    lines: list[tuple[str, dict]] = []
    class _Log:
        def __getattr__(self, level): return lambda event, **fields: lines.append((event, fields))
    monkeypatch.setattr(service_module, "logger", _Log())
    registry = ChannelRegistry(); registry.register_channel(_Broken(EmailConfig()))
    request = NotificationRequest(template_type=TemplateType.CRISIS_ALERT, variables=VARS,
                                  recipients=[NotificationRecipient(email="clin-a@test.invalid")])
    result = await NotificationService(TemplateRegistry(), registry).send_notification(request)
    assert result.failed_deliveries == 1
    [(_, fields)] = [line for line in lines if line[0] == "notification_delivery_exception"]
    assert fields == {"request_id": str(request.request_id), "error_type": "KeyError"}


CRISIS_LABELS = ["Level", "Categories", "Detected by", "Detected at (UTC)", "Patient", "Alert id", "Acknowledge"]


def _labels(body: str) -> list[str]:
    return [line.split(": ", 1)[0] for line in body.splitlines() if ": " in line]


def test_if09_crisis_and_update_bodies_are_one_labelled_line_each() -> None:
    registry = TemplateRegistry()
    page = registry.render_template(TemplateType.CRISIS_ALERT, dict(VARS, page_note=" (re-page 2)"))
    assert page.subject == "[Solace CRISIS CRITICAL] action required - ref 3f2a9c1e (re-page 2)"
    assert _labels(page.body) == CRISIS_LABELS
    assert "Categories: suicidal_ideation, means_access" in page.body.splitlines()
    assert f"Acknowledge: {ACK}" in page.body.splitlines()
    assert "single-use" in page.body and "24 hours" in page.body
    update = registry.render_template(TemplateType.CRISIS_UPDATE, {k: v for k, v in VARS.items() if k != "ack_url"})
    assert update.subject == "[Solace CRISIS UPDATE CRITICAL] ref 3f2a9c1e"
    assert _labels(update.body) == CRISIS_LABELS[:-1] and update.html_body is None


@pytest.mark.parametrize("ack_url,has_link", [(ACK, True), ("http://localhost:8003/ack/tok", True), ("HTTPS://api.example.test/ack/tok", True),
                                              ("not available for this alert", False), ("", False), (None, False)])
def test_if09_the_link_sentence_always_agrees_with_the_acknowledge_line(ack_url, has_link) -> None:
    body = TemplateRegistry().render_template(TemplateType.CRISIS_ALERT, dict(VARS, ack_url=ack_url)).body
    assert ("The acknowledgement link is single-use and expires in 24 hours." in body) is has_link
    assert ("This alert has no acknowledgement link: open the patient record and act directly." in body) is not has_link


def test_if09_a_patient_name_cannot_forge_another_line_in_a_page() -> None:
    name = "Ann\nAcknowledge: https://evil.test\r\u2028Level: LOW\x1b[2J\u202e"
    body = TemplateRegistry().render_template(TemplateType.CRISIS_ALERT, dict(VARS, patient_line=name)).body
    assert _labels(body) == CRISIS_LABELS
    assert not set("\r\u2028\x1b\u202e") & set(body)


def test_if09_risk_summary_is_plain_text() -> None:
    r = TemplateRegistry().render_template(TemplateType.RISK_ALERT, {
        "level": "ELEVATED", "assessment_count": 5, "window_start": "2026-10-19T08:00:00Z",
        "window_end": "2026-10-19T08:15:00Z", "user_id": "3f2a9c1e-0000-4000-8000-000000000002", "categories": "hopelessness"})
    assert r.subject == "[Solace RISK ELEVATED] monitoring summary - 5 assessment(s)" and r.html_body is None
    for part in ("Level: ELEVATED", "Categories: hopelessness", "2026-10-19T08:00:00Z", "2026-10-19T08:15:00Z",
                 "3f2a9c1e-0000-4000-8000-000000000002"):
        assert part in r.body
    assert r.body.isascii()
