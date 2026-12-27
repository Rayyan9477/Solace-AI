"""MVP-152: CRITICAL pages send a compact, PHI-free SMS when SMS is enabled; HIGH pages do not."""
from __future__ import annotations

import asyncio
import sys
from pathlib import Path
from types import SimpleNamespace
from urllib.parse import parse_qs
from uuid import uuid4

import httpx
import pytest
from fastapi.testclient import TestClient
from prometheus_client import REGISTRY
from structlog.testing import capture_logs

sys.path.insert(0, str(Path(__file__).parent))  # the shared helpers, also under the repository's importlib import mode

from notification_fakes import (
    FakeNotifier,
    FakeRoster,
    FixedClock,
    care_team,
    clinician,
    crisis_signal,
    make_pager,
)

from src import main
from src.domain import channels, crisis_paging
from src.domain.channels import (
    ChannelRegistry,
    ChannelType,
    DeliveryResult,
    EmailChannel,
    EmailConfig,
    SMSChannel,
    SMSConfig,
)
from src.domain.recipients import recipient_hash
from src.domain.service import NotificationRecipient, NotificationRequest, NotificationService
from src.domain.templates import RenderedTemplate, TemplateRegistry, TemplateType

GSM7 = set("@£$¥èéùìòÇ\nØø\rÅåΔ_ΦΓΛΩΠΨΣΘΞÆæßÉ !\"#¤%&'()*+,-./0123456789:;<=>?¡ABCDEFGHIJKLMNOPQRSTUVWXYZÄÖÑÜ§¿abcdefghijklmnopqrstuvwxyzäöñüà")
GSM7_TWO_SEPTETS = set("[]{}\\^~|€")  # the extension table of GSM 03.38: still 7 bit, but each one counts twice
PHONE, PHONE_2, PHONE_BACKUP = "+15555550100", "+15555550101", "+15555550102"
C1 = clinician("clin-c1@test.invalid", phone=PHONE)
C2 = clinician("clin-c2@test.invalid", phone=PHONE_2)
BACKUP = clinician("clin-c3@test.invalid", phone=PHONE_BACKUP, backup=True)
NO_PHONE = clinician("clin-c4@test.invalid")
FALLBACK = "fallback-oncall@test.invalid"
CRISIS = {"template_type": "crisis_alert", "level": "CRITICAL", "alert_ref": "3f2a9c1e"}


def _setup(*, on_call=(C1,), care_teams=None, **notifier) -> SimpleNamespace:
    clock, fake = FixedClock(), FakeNotifier(**{"sms_enabled": True, **notifier})
    pager, episodes, deliveries = make_pager(roster=FakeRoster(on_call=on_call, care_teams=care_teams), notifier=fake,
                                             clock=clock)
    return SimpleNamespace(pager=pager, episodes=episodes, deliveries=deliveries, notifier=fake, clock=clock)


def _texts(s) -> list[str]:
    return [m.address for m in s.notifier.sent if m.channel == "sms"]


def _mails(s) -> list[str]:
    return [m.address for m in s.notifier.sent if m.channel == "email"]


def _count(outcome: str, channel: str = "sms") -> float:
    return REGISTRY.get_sample_value("solace_crisis_alert_delivery_total", {"outcome": outcome, "channel": channel}) or 0.0


def _other_tasks() -> set[asyncio.Task]:
    return asyncio.all_tasks() - {asyncio.current_task()}


async def _with_texts(one_pass):
    """The result of ``one_pass`` once its SMS have ended too: the pager does not wait for them."""
    result = await one_pass
    async with asyncio.timeout(3):
        await asyncio.gather(*_other_tasks())
    return result


# --- The text -------------------------------------------------------------------------------------------------------------


def test_mvp_152_formatter_is_compact_and_gsm7() -> None:
    text = SMSChannel._format_crisis_sms({"template_type": "crisis_alert", "level": "CRITICAL", "alert_ref": "3f2a9c1e"})
    assert text == "[Solace CRISIS CRITICAL] ref 3f2a9c1e - check email and acknowledge"
    assert set(text) <= GSM7 | GSM7_TWO_SEPTETS
    assert len(text) + sum(character in GSM7_TWO_SEPTETS for character in text) <= 160


def _provider(answer=None, **config) -> tuple[SMSChannel, list[httpx.Request]]:
    """The real channel on a provider that accepts, or does what ``answer()`` does, and the requests it got."""
    requests: list[httpx.Request] = []

    async def handle(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        if answer is None:
            return httpx.Response(201, json={"sid": "SM0123456789", "num_segments": "1"})
        return await answer()

    channel = SMSChannel(SMSConfig(**{"provider_url": "https://sms.test.invalid", "account_sid": "AC-synthetic",
                                      "auth_token": "synthetic-token", "from_number": "+15555550199", "max_retries": 0,
                                      **config}))
    channel._client = httpx.AsyncClient(transport=httpx.MockTransport(handle))
    return channel, requests


def _body(request: httpx.Request) -> dict[str, str]:
    return {name: value for name, [value] in parse_qs(request.content.decode()).items()}


async def test_the_channel_sends_the_compact_text_and_nothing_of_the_subject_or_the_body() -> None:
    channel, requests = _provider()
    result = await channel.send(PHONE, "Taylor subject", "Taylor body", None, dict(CRISIS))
    assert result.success and result.message_id == "SM0123456789"
    [request] = requests
    assert _body(request) == {"From": "+15555550199", "To": PHONE,
                              "Body": "[Solace CRISIS CRITICAL] ref 3f2a9c1e - check email and acknowledge"}


@pytest.mark.parametrize("metadata", [
    {**CRISIS, "level": ""}, {**CRISIS, "level": "ELEVATED"}, {**CRISIS, "level": "critical"}, {**CRISIS, "level": None},
    {**CRISIS, "alert_ref": ""}, {**CRISIS, "alert_ref": "Taylor Q"}, {**CRISIS, "alert_ref": "3f2a9c1e\n"},
    {**CRISIS, "alert_ref": "3f2a9c1e0"}, {**CRISIS, "alert_ref": 12345678},
    {"template_type": "crisis_alert"}, {**CRISIS, "template_type": "crisis_update"},
    {**CRISIS, "template_type": "crisis_escalation"},
], ids=repr)
async def test_a_crisis_message_without_the_compact_form_never_leaves(metadata) -> None:
    channel, requests = _provider()
    result = await channel.send(PHONE, "Taylor subject", "Taylor body", None, metadata)
    assert not result.success and result.error_message == "SMSContentRefused" and requests == []


@pytest.mark.parametrize("template_type", ["crisis_alert", "crisis_update", "crisis_escalation"])
async def test_a_refused_message_is_not_tried_again_with_the_default_retries(template_type) -> None:
    """The text cannot get better: 4 attempts with pauses held the caller of ``/sms`` for 6 s."""
    channel, requests = _provider(max_retries=SMSConfig().max_retries)
    assert channel._config.max_retries == 3
    with capture_logs() as logs:
        async with asyncio.timeout(0.9):                           # the first pause alone is 1 s
            result = await channel.send(PHONE, "Taylor subject", "Taylor body", None, {"template_type": template_type})
    assert (result.success, result.error_message, requests) == (False, "SMSContentRefused", [])
    [line] = [e for e in logs if e["event"] == "notification_delivery_failed"]
    assert (line["log_level"], line["error_type"]) == ("warning", "SMSContentRefused")


class _BrokenBody(httpx.AsyncByteStream):
    """The provider has answered 201; its body then hangs or breaks off."""

    def __init__(self, *, hang: bool) -> None:
        self.hang = hang

    async def __aiter__(self):
        yield b'{"sid": '
        if self.hang:
            await asyncio.sleep(60)
        raise httpx.ReadError("synthetic")


UNREADABLE = {
    "text": lambda: httpx.Response(201, text="queued"), "empty": lambda: httpx.Response(204),
    "a list": lambda: httpx.Response(200, json=["SM1"]), "a sid that is no text": lambda: httpx.Response(200, json={"sid": 7}),
    "not utf-8": lambda: httpx.Response(200, content=b"\xff\xfe\xfa"),
    "not gzip": lambda: httpx.Response(201, headers={"content-encoding": "gzip"}, stream=httpx.ByteStream(b"queued")),
    "breaks off": lambda: httpx.Response(201, stream=_BrokenBody(hang=False)),
    "hangs": lambda: httpx.Response(201, stream=_BrokenBody(hang=True)),
}


@pytest.mark.parametrize("body", UNREADABLE)
async def test_every_2xx_is_a_sent_sms_whatever_its_body_says(body: str, monkeypatch) -> None:
    monkeypatch.setattr(channels, "_SMS_ANSWER_TIMEOUT_SECONDS", 0.1, raising=False)

    async def answer() -> httpx.Response:
        return UNREADABLE[body]()

    channel, requests = _provider(answer)
    result = await channel.send(PHONE, "", "x", None, dict(CRISIS), attempt_timeout_seconds=2)
    assert (result.success, result.message_id, result.error_message, len(requests)) == (True, None, None, 1)


async def test_the_client_gives_up_a_connection_before_the_pager_gives_up_the_attempt() -> None:
    """So that a provider that cannot be reached is a ``ConnectTimeout``, which certainly sent nothing."""
    timeout = (await SMSChannel(SMSConfig())._get_client()).timeout
    assert max(timeout.connect, timeout.pool) < crisis_paging.CRISIS_DELIVERY_TIMEOUT_SECONDS < timeout.read == 30
    assert (await SMSChannel(SMSConfig(timeout_seconds=2))._get_client()).timeout == httpx.Timeout(2)


async def test_an_ordinary_sms_keeps_its_subject_and_body() -> None:
    channel, requests = _provider()
    assert (await channel.send(PHONE, "Reminder", "At ten", None, {"template_type": "appointment_reminder"})).success
    assert _body(requests[0])["Body"] == "Reminder\n\nAt ten"


VARIABLES = {name: "Taylor Q" for name in (
    "level", "categories", "sources", "detected_at", "alert_id", "alert_ref", "patient_line", "ack_url", "page_note",
    "patient_name", "patient_id", "risk_level", "assessment_summary", "dashboard_link")}


@pytest.mark.parametrize("template", [TemplateType.CRISIS_ALERT, TemplateType.CRISIS_UPDATE, TemplateType.CRISIS_ESCALATION])
async def test_a_crisis_template_through_the_general_send_path_is_refused_as_an_sms(template: TemplateType) -> None:
    """``/sms`` and ``/send`` end in ``send_notification``: today they would post the patient's name."""
    channel, requests = _provider()
    registry = ChannelRegistry()
    registry.register_channel(channel)
    result = await NotificationService(TemplateRegistry(), registry).send_notification(NotificationRequest(
        template_type=template, recipients=[NotificationRecipient(phone=PHONE)], channels=[ChannelType.SMS],
        variables=VARIABLES))
    assert (result.successful_deliveries, result.failed_deliveries, requests) == (0, 1, [])
    assert [r.error_message for r in result.delivery_results] == ["SMSContentRefused"]


# --- Which pages, and to whom ---------------------------------------------------------------------------------------------


@pytest.mark.parametrize("level,sms", [("CRITICAL", 1), ("HIGH", 0)])
async def test_mvp_152_only_critical_pages_send_sms(level, sms) -> None:
    notifier = FakeNotifier(sms_enabled=True)
    pager, _, _ = make_pager(roster=FakeRoster(on_call=[C1]), notifier=notifier, clock=FixedClock())
    await _with_texts(pager.handle_detection(crisis_signal(uuid4(), level)))
    texts = [s for s in notifier.sent if s.channel == "sms"]
    assert len(texts) == sms
    if sms:
        assert texts[0].address == "+15555550100" and texts[0].body.startswith("[Solace CRISIS CRITICAL]")


async def test_every_clinician_of_the_tier_with_a_phone_number_gets_one_beside_the_mail() -> None:
    user = uuid4()
    s = _setup(care_teams={user: care_team(user, C1, C2, NO_PHONE)})
    outcome = await _with_texts(s.pager.handle_detection(crisis_signal(user)))
    assert sorted(_mails(s)) == sorted([C1.email, C2.email, NO_PHONE.email]) and sorted(_texts(s)) == [PHONE, PHONE_2]
    assert outcome.clinician_deliveries == 3                      # people, not messages
    status = await s.deliveries.page_status(alert_id=outcome.alert_id, page_seq=1)
    assert status[recipient_hash(C1.email), "sms"] == status[recipient_hash(C1.email), "email"] == "DELIVERED"
    [first] = [r for r in s.deliveries.records() if (r.channel, r.recipient_hash) == ("sms", recipient_hash(C1.email))]
    assert (first.kind, first.template_id, first.page_seq, first.recipient_role, first.subject_user_id) == (
        "crisis_page", "crisis_alert", 1, "care_team", user)


async def test_without_an_sms_channel_there_is_no_claim_and_no_attempt() -> None:
    s = _setup(sms_enabled=False)
    await _with_texts(s.pager.handle_detection(crisis_signal(uuid4())))
    assert s.notifier.attempts == [C1.email] and [r.channel for r in s.deliveries.records()] == ["email"]


async def test_an_update_sends_no_sms() -> None:
    s, user = _setup(), uuid4()
    outcome = await _with_texts(s.pager.handle_detection(crisis_signal(user)))
    await s.episodes.acknowledge(outcome.alert_id, clinician_id=C1.user_id, now=s.clock())
    s.clock.advance(1)
    await _with_texts(s.pager.handle_detection(crisis_signal(user)))
    assert len(_mails(s)) == 2 and _texts(s) == [PHONE]


async def test_a_repage_sends_one_more_to_each_backup() -> None:
    s = _setup(on_call=(C1, BACKUP))
    await _with_texts(s.pager.handle_detection(crisis_signal(uuid4())))
    assert _texts(s) == [PHONE]
    s.clock.advance(900)
    assert await _with_texts(s.pager.repage_due()) == 1
    assert _texts(s) == [PHONE, PHONE_BACKUP]
    s.clock.advance(900)
    assert await _with_texts(s.pager.repage_due()) == 1
    assert _texts(s) == [PHONE, PHONE_BACKUP, PHONE_BACKUP]


async def test_an_episode_that_rises_to_critical_sends_one_and_its_repages_too() -> None:
    s, user = _setup(on_call=(C1, BACKUP)), uuid4()
    await _with_texts(s.pager.handle_detection(crisis_signal(user, "HIGH")))
    assert _texts(s) == []
    s.clock.advance(1)
    await _with_texts(s.pager.handle_detection(crisis_signal(user, "CRITICAL")))
    assert _texts(s) == [PHONE]
    s.clock.advance(1)
    await _with_texts(s.pager.handle_detection(crisis_signal(user, "HIGH")))    # nothing more is sent for a lower level
    assert _texts(s) == [PHONE]
    s.clock.advance(900)
    assert await _with_texts(s.pager.repage_due()) == 1
    assert _texts(s) == [PHONE, PHONE_BACKUP]


async def test_the_sms_gets_no_acknowledgement_token(monkeypatch) -> None:
    s, issued = _setup(), []
    issue = s.episodes.issue_ack_token

    async def counted(*args, **kw):
        issued.append(kw["recipient_hash"])
        return await issue(*args, **kw)

    monkeypatch.setattr(s.episodes, "issue_ack_token", counted)
    await _with_texts(s.pager.handle_detection(crisis_signal(uuid4())))
    assert _texts(s) == [PHONE] and issued == [recipient_hash(C1.email)]


class _FakeEmail(EmailChannel):
    async def _deliver(self, recipient, subject, body, html_body, metadata) -> DeliveryResult:
        self.bodies.append(body)
        return DeliveryResult(channel_type=ChannelType.EMAIL, recipient=recipient, success=True)


async def test_the_provider_gets_no_name_of_a_patient_who_consented(monkeypatch) -> None:
    """The real service and channel. The rendered text must be the compact one too, not the mail (ruling 3)."""
    (channel, requests), email, user = _provider(), _FakeEmail(EmailConfig()), uuid4()
    email.bodies, registry, rendered = [], ChannelRegistry(), []
    registry.register_channel(email)
    registry.register_channel(channel)
    service = NotificationService(TemplateRegistry(), registry)
    deliver = service.deliver_one

    async def seen(channel_type, target, template: RenderedTemplate, **kw):
        if channel_type is ChannelType.SMS:
            rendered.append(template)
        return await deliver(channel_type, target, template, **kw)

    monkeypatch.setattr(service, "deliver_one", seen)
    team = care_team(user, C1, consent=True, name="Taylor Q", email="taylor@test.invalid", phone="+15555550142")
    pager, _, _ = make_pager(roster=FakeRoster(care_teams={user: team}), notifier=service, clock=FixedClock())
    outcome = await _with_texts(pager.handle_detection(crisis_signal(user)))
    assert "Taylor Q" in email.bodies[0]                          # the mail does name the patient
    text = f"[Solace CRISIS CRITICAL] ref {str(outcome.alert_id)[:8]} - check email and acknowledge"
    [request] = requests
    assert _body(request) == {"From": "+15555550199", "To": PHONE, "Body": text}
    [template] = rendered
    assert (template.template_type, template.subject, template.body, template.html_body) == (
        TemplateType.CRISIS_ALERT, "", text, None)


# --- The mail decides -----------------------------------------------------------------------------------------------------


async def test_an_accepted_sms_does_not_close_a_page_whose_mail_was_refused() -> None:
    """The link is only in the mail, and the provider's answer means "queued" (ruling 1)."""
    user = uuid4()
    s = _setup(care_teams={user: care_team(user, C1)}, on_call=(C2,), reject={C1.email, C2.email})
    outcome = await _with_texts(s.pager.handle_detection(crisis_signal(user)))
    assert (outcome.clinician_deliveries, outcome.fallback_delivered) == (0, True)
    assert sorted(_texts(s)) == [PHONE, PHONE_2]                   # the second tier was paged
    for _ in range(3):
        s.clock.advance(15)
        assert await _with_texts(s.pager.retry_pending_pages()) == 0
    assert (await s.episodes.get(outcome.alert_id)).page_count == 0
    assert sorted(_texts(s)) == [PHONE, PHONE_2]                   # one each in all, over three sweeps
    assert s.notifier.attempts.count(C1.email) == s.notifier.attempts.count(C2.email) == 4
    s.notifier.reject.clear()
    s.clock.advance(15)
    assert await _with_texts(s.pager.retry_pending_pages()) == 1
    assert (await s.episodes.get(outcome.alert_id)).page_count == 1


async def test_a_refused_sms_is_counted_and_recorded_and_the_page_is_complete() -> None:
    s = _setup(reject={PHONE})
    before = _count("failed"), _count("failed", "email"), _count("delivered", "email")
    with capture_logs() as logs:
        outcome = await _with_texts(s.pager.handle_detection(crisis_signal(uuid4())))
    assert (outcome.clinician_deliveries, (await s.episodes.get(outcome.alert_id)).page_count) == (1, 1)
    assert (_count("failed"), _count("failed", "email"), _count("delivered", "email")) == (
        before[0] + 1, before[1], before[2] + 1)
    status = await s.deliveries.page_status(alert_id=outcome.alert_id, page_seq=1)
    assert status == {(recipient_hash(C1.email), "email"): "DELIVERED", (recipient_hash(C1.email), "sms"): "FAILED"}
    attempts = [(e["channel"], e["outcome"]) for e in logs if e["event"] == "crisis_page_attempt"]
    assert sorted(attempts) == [("email", "delivered"), ("sms", "failed")]
    assert "5555550100" not in repr(logs) and "test.invalid" not in repr(logs)


async def test_a_failed_sms_is_tried_again_with_a_page_that_is_still_pending() -> None:
    s = _setup(reject={C1.email, PHONE})
    await _with_texts(s.pager.handle_detection(crisis_signal(uuid4())))
    s.notifier.reject = {C1.email}
    s.clock.advance(15)
    await _with_texts(s.pager.retry_pending_pages())
    assert _texts(s) == [PHONE]


async def test_an_accepted_sms_is_counted_as_delivered_on_its_own_channel() -> None:
    before = _count("delivered"), _count("delivered", "email")
    await _with_texts(_setup().pager.handle_detection(crisis_signal(uuid4())))
    assert (_count("delivered"), _count("delivered", "email")) == (before[0] + 1, before[1] + 1)


@pytest.mark.parametrize("broken", ["claim", "record_attempt", "deliver_one"])
async def test_an_sms_that_raises_changes_nothing_for_the_mail_or_the_detection(monkeypatch, broken: str) -> None:
    s = _setup()
    owner = s.notifier if broken == "deliver_one" else s.deliveries
    original, sms_claims, failed = getattr(owner, broken), [], _count("failed")
    claim = s.deliveries.claim

    async def remembered(**kw):
        made = await claim(**kw)
        if kw["channel"] == "sms":
            sms_claims.append(made)
        return made

    async def fails_for_sms(*args, **kw):
        if kw.get("channel") == "sms" or (args and (args[0] is ChannelType.SMS or args[0] in sms_claims)):
            raise RuntimeError("synthetic +15555550100")
        return await original(*args, **kw)

    if broken != "claim":
        monkeypatch.setattr(s.deliveries, "claim", remembered)
    monkeypatch.setattr(owner, broken, fails_for_sms)
    with capture_logs() as logs:
        outcome = await _with_texts(s.pager.handle_detection(crisis_signal(uuid4())))
    assert (outcome.clinician_deliveries, (await s.episodes.get(outcome.alert_id)).page_count) == (1, 1)
    [line] = [e for e in logs if e["event"] == "crisis_sms_failed"]
    assert (line["log_level"], line["alert_ref"], line["error_type"]) == ("error", str(outcome.alert_id)[:8], "RuntimeError")
    assert "synthetic" not in repr(logs)
    # A lost record follows an SMS that the provider took, so only the other two are failures.
    assert _count("failed") == failed + (0 if broken == "record_attempt" else 1)


# --- The provider takes it and the mail fails --------------------------------------------------------------------------------


class _DeadRelay(EmailChannel):
    async def _deliver(self, recipient, subject, body, html_body, metadata) -> DeliveryResult:
        raise ConnectionError("synthetic")


async def _seconds_of_the_sms(answer, sweeps: int) -> list[int]:
    """One CRITICAL page and its retries on the real service and channel; when the provider got a request."""
    channel, requests = _provider(answer)
    registry = ChannelRegistry()
    registry.register_channel(channel)
    registry.register_channel(_DeadRelay(EmailConfig()))
    clock = FixedClock()
    pager, episodes, _ = make_pager(roster=FakeRoster(on_call=[C1]), clock=clock,
                                    notifier=NotificationService(TemplateRegistry(), registry))
    outcome = await _with_texts(pager.handle_detection(crisis_signal(uuid4())))
    seconds = [0] * len(requests)
    for sweep in range(1, sweeps + 1):
        clock.advance(15)
        await _with_texts(pager.retry_pending_pages())
        seconds += [15 * sweep] * (len(requests) - len(seconds))
    assert (await episodes.get(outcome.alert_id)).page_count == 0   # the mail is still owed
    return seconds


async def test_an_accepted_sms_with_an_unreadable_answer_is_never_repeated() -> None:
    async def answer() -> httpx.Response:
        return httpx.Response(201, text="queued")

    assert await _seconds_of_the_sms(answer, 40) == [0]


async def _late() -> httpx.Response:
    await asyncio.sleep(60)
    return httpx.Response(201, json={"sid": "SM0123456789"})


async def _lost_answer() -> httpx.Response:
    raise httpx.ReadError("synthetic")


def _status(code: int):
    async def answer() -> httpx.Response:
        return httpx.Response(code)

    return answer


MAYBE_TAKEN = [pytest.param(_late, id="late"), pytest.param(_lost_answer, id="lost"),
               *(pytest.param(_status(code), id=str(code)) for code in (500, 502, 504))]


@pytest.mark.parametrize("answer", MAYBE_TAKEN)
async def test_an_sms_that_the_provider_may_have_taken_is_repeated_at_once_and_after_a_pause_only(monkeypatch, answer) -> None:
    monkeypatch.setattr(crisis_paging, "CRISIS_DELIVERY_TIMEOUT_SECONDS", 0.05)
    with capture_logs() as logs:
        assert await _seconds_of_the_sms(answer, 40) == [0, 15, 195]
    [line] = [e for e in logs if e["event"] == "crisis_sms_not_repeated"]
    assert line["log_level"] == "warning" and "5555550100" not in repr(logs)


async def _unreachable() -> httpx.Response:
    raise httpx.ConnectError("synthetic")


async def _connect_timeout() -> httpx.Response:
    raise httpx.ConnectTimeout("synthetic")


@pytest.mark.parametrize("answer", [_unreachable, _connect_timeout, _status(429), _status(503)],
                         ids=["unreachable", "connect_timeout", "429", "503"])
async def test_an_sms_that_certainly_did_not_go_out_is_tried_in_every_sweep(answer) -> None:
    """An outage of the network stops the mail and the SMS together. The SMS must not be given up meanwhile."""
    assert await _seconds_of_the_sms(answer, 8) == list(range(0, 121, 15))


@pytest.mark.parametrize("code,arrives_at", [(429, 30), (503, 30), (500, 195), (502, 195), (504, 195)])
async def test_a_short_outage_of_the_provider_does_not_cost_the_page_its_sms(code: int, arrives_at: int) -> None:
    """The first two attempts fall into the outage, the mail fails for longer."""
    left = [code, code]

    async def answer() -> httpx.Response:
        return httpx.Response(left.pop() if left else 201, json={"sid": "SM0123456789"})

    assert await _seconds_of_the_sms(answer, 40) == [0, 15, arrives_at]


async def test_an_sms_whose_record_is_lost_is_repeated_at_once_and_after_a_pause_only(monkeypatch) -> None:
    s = _setup(reject={C1.email, FALLBACK})
    record = s.deliveries.record_attempt

    async def lost(claim, *, delivered, **kw):
        if delivered:
            raise ConnectionError("synthetic")
        await record(claim, delivered=delivered, **kw)

    monkeypatch.setattr(s.deliveries, "record_attempt", lost)
    await _with_texts(s.pager.handle_detection(crisis_signal(uuid4())))
    for expected in [2] * 12 + [3] * 28:
        s.clock.advance(15)
        await _with_texts(s.pager.retry_pending_pages())
        assert _texts(s) == [PHONE] * expected


@pytest.mark.parametrize("step", [-86_400, -3600, 3600, 86_400])
async def test_a_clock_that_was_set_neither_holds_the_last_sms_back_nor_sends_it_early(monkeypatch, step: int) -> None:
    """As for the mail of a page (WS-13.F8): the pause is an elapsed time."""
    s = _setup(reject={C1.email, FALLBACK})
    record = s.deliveries.record_attempt

    async def lost(claim, *, delivered, **kw):
        if delivered:
            raise ConnectionError("synthetic")
        await record(claim, delivered=delivered, **kw)

    monkeypatch.setattr(s.deliveries, "record_attempt", lost)
    await _with_texts(s.pager.handle_detection(crisis_signal(uuid4())))
    s.clock.advance(15)
    await _with_texts(s.pager.retry_pending_pages())
    s.clock.step(step)
    for expected in [2] * 11 + [3] * 4:
        s.clock.advance(15)
        await _with_texts(s.pager.retry_pending_pages())
        assert _texts(s) == [PHONE] * expected


async def test_the_next_page_has_an_allowance_of_its_own_and_a_finished_page_leaves_nothing_behind(monkeypatch) -> None:
    monkeypatch.setattr(crisis_paging, "CRISIS_DELIVERY_TIMEOUT_SECONDS", 0.05)
    s, user = _setup(reject={C1.email}, hang={PHONE}), uuid4()
    await _with_texts(s.pager.handle_detection(crisis_signal(user)))
    for _ in range(3):
        s.clock.advance(15)
        await _with_texts(s.pager.retry_pending_pages())
    assert s.notifier.attempts.count(PHONE) == 2
    s.notifier.reject.clear()
    s.clock.advance(15)
    assert await _with_texts(s.pager.retry_pending_pages()) == 1
    s.notifier.hang.clear()
    outcome = await _with_texts(s.pager.handle_detection(crisis_signal(uuid4())))
    assert _texts(s) == [PHONE] and outcome.clinician_deliveries == 1
    await _with_texts(s.pager.retry_pending_pages())
    assert s.pager._maybe_texted == {} == s.pager._texts


# --- An SMS that hangs ----------------------------------------------------------------------------------------------------
# Its timeout is 8 s here, unless a test sets it: whatever waited for it could not happen within the 3 s of the tests.


@pytest.fixture
async def cut_off():
    """Ends the SMS that still hang when the test is over."""
    yield
    for task in (tasks := _other_tasks()):
        task.cancel()
    await asyncio.gather(*tasks, return_exceptions=True)


async def test_a_hanging_sms_delays_neither_the_page_nor_the_second_tier(cut_off) -> None:
    user = uuid4()
    s = _setup(care_teams={user: care_team(user, C1)}, on_call=(C2,), hang={PHONE}, reject={C1.email})
    async with asyncio.timeout(3):
        outcome = await s.pager.handle_detection(crisis_signal(user))
    assert outcome.clinician_deliveries == 1 and C2.email in _mails(s)
    assert (await s.episodes.get(outcome.alert_id)).page_count == 1


async def test_a_hanging_sms_does_not_hold_up_the_next_patient(cut_off) -> None:
    """The consumer handles the events of one partition one after the other, and patients share partitions."""
    s = _setup(hang={PHONE})
    async with asyncio.timeout(3):
        for _ in range(4):
            await s.pager.handle_detection(crisis_signal(uuid4()))
    assert _mails(s) == [C1.email] * 4 and s.notifier.attempts.count(PHONE) == 4


async def test_hanging_sms_do_not_hold_up_a_recovery_sweep_or_the_repages(cut_off) -> None:
    s, pages = _setup(on_call=(C1, BACKUP), reject={C1.email, BACKUP.email, FALLBACK, PHONE, PHONE_BACKUP}), 12
    assert pages > 2 * crisis_paging.MAX_CONCURRENT_RETRIES
    for _ in range(pages):
        await _with_texts(s.pager.handle_detection(crisis_signal(uuid4())))
    s.notifier.reject.clear()
    s.notifier.hang = {PHONE, PHONE_BACKUP}
    s.clock.advance(15)
    async with asyncio.timeout(3):
        assert await s.pager.retry_pending_pages() == pages
    assert _mails(s).count(C1.email) == pages
    s.clock.advance(900)
    async with asyncio.timeout(3):
        assert await s.pager.repage_due() == pages
    assert _mails(s).count(BACKUP.email) == pages


async def test_no_second_sms_starts_while_one_is_in_hand(cut_off) -> None:
    s = _setup(hang={PHONE}, reject={C1.email})
    async with asyncio.timeout(3):
        await s.pager.handle_detection(crisis_signal(uuid4()))
        for _ in range(3):
            s.clock.advance(15)
            await s.pager.retry_pending_pages()
    assert s.notifier.attempts.count(C1.email) == 4 and s.notifier.attempts.count(PHONE) == 1


async def test_a_hanging_sms_ends_with_its_own_timeout_and_the_mail_result_stands(monkeypatch) -> None:
    monkeypatch.setattr(crisis_paging, "CRISIS_DELIVERY_TIMEOUT_SECONDS", 0.2)
    user = uuid4()
    s = _setup(care_teams={user: care_team(user, C1)}, on_call=(C2,), reject={C1.email, C2.email}, hang={PHONE, PHONE_2})
    failed = _count("failed")
    outcome = await _with_texts(s.pager.handle_detection(crisis_signal(user)))
    assert (outcome.clinician_deliveries, outcome.fallback_delivered) == (0, True)
    assert _count("failed") == failed + 2 and _other_tasks() == set()


async def test_a_cancelled_detection_leaves_its_sms_alone_and_the_sweep_does_not_repeat_it(cut_off) -> None:
    """The consumer cancels a handler after 30 s. The sweep then sends the mail; the SMS is still in hand."""
    s = _setup(hang={C1.email, PHONE})
    with pytest.raises(TimeoutError):
        await asyncio.wait_for(s.pager.handle_detection(crisis_signal(uuid4())), 0.1)
    s.notifier.hang.clear()
    s.clock.advance(15)
    assert await s.pager.retry_pending_pages() == 1
    assert _mails(s) == [C1.email] and s.notifier.attempts.count(PHONE) == 1 and _texts(s) == []


# --- Shutdown -------------------------------------------------------------------------------------------------------------


class _SlowSMS(FakeNotifier):
    """The provider takes an SMS after ``seconds``."""

    seconds = 0.3

    async def deliver_one(self, channel_type, target, rendered, *, timeout_seconds, metadata=None):
        if channel_type is ChannelType.SMS:
            await asyncio.sleep(self.seconds)
        return await super().deliver_one(channel_type, target, rendered, timeout_seconds=timeout_seconds, metadata=metadata)


def _stop_with_an_sms_in_hand(monkeypatch, notifier: FakeNotifier) -> tuple[list[str], list]:
    """The real lifespan ends with an SMS in hand. Returns the steps in the order of their registration and the records."""
    from solace_infrastructure.runtime.bootstrap import ServiceRuntime

    steps, register = [], ServiceRuntime.register_shutdown
    consume = main._start_crisis_consumer
    monkeypatch.setenv("EVENTS_ENABLED", "false")
    monkeypatch.setattr(ServiceRuntime, "register_shutdown",
                        lambda self, name, closer: (steps.append(name), register(self, name, closer))[1])
    monkeypatch.setattr(main, "_start_crisis_consumer", lambda *a, **kw: (steps.append("consumer"), consume(*a, **kw))[1])
    with TestClient(main.app) as client:
        pager = main.app.state.pager
        pager._notifier, pager._roster = notifier, FakeRoster(on_call=[C1])
        assert client.portal.call(pager.handle_detection, crisis_signal(uuid4())).clinician_deliveries == 1
        assert [m.channel for m in notifier.sent] == ["email"]
        return steps, main.app.state.deliveries


def test_an_sms_in_hand_is_finished_and_recorded_on_shutdown(monkeypatch) -> None:
    notifier = _SlowSMS(sms_enabled=True)
    steps, deliveries = _stop_with_an_sms_in_hand(monkeypatch, notifier)
    assert [m.address for m in notifier.sent] == [C1.email, PHONE]
    assert {r.channel: r.status for r in deliveries.records()} == {"email": "DELIVERED", "sms": "DELIVERED"}
    # Closers run in reverse order: the consumer and the sweeps end first, because a page in hand can still start one.
    assert steps.index("crisis_sms_drain") < steps.index("consumer") < steps.index("sweeps_drain")


async def test_an_sms_that_hangs_holds_the_shutdown_for_a_bounded_time(monkeypatch) -> None:
    from solace_infrastructure.runtime.bootstrap import SHUTDOWN_STEP_TIMEOUT_SECONDS
    assert crisis_paging.SMS_STOP_SECONDS < SHUTDOWN_STEP_TIMEOUT_SECONDS  # else the runtime cuts the wait off
    monkeypatch.setattr(crisis_paging, "SMS_STOP_SECONDS", 0.1)
    s = _setup(hang={PHONE})
    await s.pager.end_texts()                                      # nothing in hand
    await s.pager.handle_detection(crisis_signal(uuid4()))
    with capture_logs() as logs:
        async with asyncio.timeout(2):
            await s.pager.end_texts()
    assert _other_tasks() == set() and s.pager._texts == {}
    [line] = [e for e in logs if e["event"] == "crisis_sms_cut_off"]
    assert (line["log_level"], line["count"]) == ("warning", 1)
