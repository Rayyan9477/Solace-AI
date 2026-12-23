"""MVP-039 (WS-05.9): the ops-alert helpers of solace_testing.e2e and the alerting suite's own rules.

No stack: a fake mail sink keeps SmtpSink's ``messages`` semantics, and the suite's bodies run on a stub stack.
Synthetic data only.
"""
from __future__ import annotations

import inspect
import re
from types import SimpleNamespace

import pytest
import yaml

from solace_testing import e2e
from solace_testing.e2e import (
    ROOT,
    ComposeError,
    running_services,
    wait_alert_quiet,
    wait_for_alert,
)
from solace_testing.e2e_manifest import (
    DEFAULT_MANIFEST_DIR,
    MANIFEST_NAME,
    HopFailure,
    load_manifest,
)
from solace_testing.realinfra import MailMessage

OPS = "ops-alerts@test.invalid"
NOTIFICATION = "notification-service"
GROUP = "solace-group-notifications"


def _mail(id_: str, status: str, alert: str, service: str = "", *, to: str = OPS, text: str = "Firing:\n") -> MailMessage:
    return MailMessage(id=id_, to=[to], subject=f"[Solace ALERT {status}] {alert} {service}", text=text, headers={})


class Mail:
    def __init__(self, *held: MailMessage) -> None:
        self.held = list(held)

    def messages(self, to=None, subject_contains=""):
        return [m for m in self.held if (to is None or to in m.to) and subject_contains in m.subject]


class AlertStack:
    """``active``: what Prometheus answers, one entry per query (the last one stays)."""

    def __init__(self, *held: MailMessage, active: tuple[str, ...] = ("",)) -> None:
        self.mail, self.active, self.queries = Mail(*held), list(active), []

    def compose(self, *args, **kwargs):
        self.queries.append(args)
        return SimpleNamespace(stdout=self.active.pop(0) if len(self.active) > 1 else self.active[0])


@pytest.fixture
def clock(monkeypatch):
    """Virtual time; ``clock.at(seconds, action)`` runs an action once that much has passed."""
    now, due = [0.0], []

    def sleep(seconds: float) -> None:
        assert seconds > 0, "a busy loop"
        now[0] += seconds
        for item in [d for d in due if d[0] <= now[0]]:
            due.remove(item)
            item[1]()

    monkeypatch.setattr(e2e.time, "sleep", sleep)
    monkeypatch.setattr(e2e.time, "monotonic", lambda: now[0])
    return SimpleNamespace(now=lambda: now[0], at=lambda seconds, action: due.append((seconds, action)))


# ------------------------------------------------------------------------------------------------- wait_for_alert


def test_mvp_039_wait_for_alert_returns_the_firing_mail_of_that_alert(clock):
    wanted = _mail("m1", "FIRING", "ServiceNotReady", NOTIFICATION)
    stack = AlertStack(_mail("m0", "FIRING", "CrisisMetricMissing"))
    clock.at(20, lambda: stack.mail.held.append(wanted))
    assert wait_for_alert(stack, "ServiceNotReady", 60) == wanted
    assert clock.now() < 60


@pytest.mark.parametrize(("held", "wanted"), [
    (_mail("m", "RESOLVED", "DLQUnresolved"), {}),                                          # over, not firing
    (_mail("m", "FIRING", "DLQUnresolvedSoon"), {}),                                        # another alert, same prefix
    (_mail("m", "FIRING", "DLQUnresolved", to="user-000000000001@test.invalid"), {}),       # not the ops mailbox
    (_mail("old", "FIRING", "DLQUnresolved"), {"seen": {"old"}}),                           # an earlier test's mail
    (_mail("m", "FIRING", "DLQUnresolved", "other-service"), {"service": NOTIFICATION}),
    (_mail("m", "FIRING", "DLQUnresolved", text="Firing:\n - group = other\n"), {"contains": GROUP}),
    (_mail("m", "FIRING", "DLQUnresolved", text=f"Firing:\r\n - group = other\r\nResolved:\r\n - group = {GROUP}\r\n"),
     {"contains": GROUP}),
], ids=["resolved", "prefix", "mailbox", "seen", "service", "label", "label-resolved"])
def test_mvp_039_wait_for_alert_never_takes_a_mail_that_proves_nothing(clock, held, wanted):
    with pytest.raises(TimeoutError, match="^no DLQUnresolved alert mail to the ops mailbox within 30s$"):
        wait_for_alert(AlertStack(held), "DLQUnresolved", 30, **wanted)
    assert clock.now() == 30


def test_mvp_039_two_alerts_of_one_name_in_one_mail_are_one_answer(clock):
    text = "Firing:\nLabels:\n - alertname = CrisisAlertDeliveryFailed\nLabels:\n - alertname = CrisisAlertDeliveryFailed\n - failing = now\n"
    mail = _mail("m", "FIRING", "CrisisAlertDeliveryFailed", text=text)
    assert wait_for_alert(AlertStack(mail), "CrisisAlertDeliveryFailed", 1, contains="failing = now") == mail


# ----------------------------------------------------------------------------------------------- wait_alert_quiet


def test_mvp_039_an_alert_is_quiet_when_prometheus_and_the_last_mail_say_so(clock):
    old = _mail("m1", "FIRING", "ServiceNotReady", NOTIFICATION)
    stack = AlertStack(old, _mail("x", "FIRING", "ServiceNotReady", "memory-service"),
                       active=("ALERTS{} => 1 @[0]", "ALERTS{} => 1 @[0]", ""))
    clock.at(60, lambda: stack.mail.held.append(_mail("m2", "RESOLVED", "ServiceNotReady", NOTIFICATION)))
    assert wait_alert_quiet(stack, "ServiceNotReady", 300, service=NOTIFICATION) == {"m1", "m2"}
    assert clock.now() >= 60, "Alertmanager mails a new episode only after it mailed the end of the last one"
    query = stack.queries[0]
    assert query[:3] == ("exec", "-T", "prometheus")
    assert query[-1] == 'ALERTS{alertname="ServiceNotReady",service="notification-service"}'


def test_mvp_039_every_service_of_an_alert_must_be_quiet(clock):
    stack = AlertStack(_mail("a", "FIRING", "CrisisOutboxBacklog", "safety-service"),
                       _mail("b", "RESOLVED", "CrisisOutboxBacklog", "orchestrator-service"))
    with pytest.raises(TimeoutError, match="CrisisOutboxBacklog"):
        wait_alert_quiet(stack, "CrisisOutboxBacklog", 60)
    assert stack.queries[0][-1] == 'ALERTS{alertname="CrisisOutboxBacklog"}'


def test_mvp_039_a_pending_alert_is_not_quiet(clock):
    with pytest.raises(TimeoutError, match="ServiceNotReady is still pending or firing after 60s"):
        wait_alert_quiet(AlertStack(active=('ALERTS{alertstate="pending"} => 1 @[0]',)), "ServiceNotReady", 60)


HELD = "Labels:\n - alertname = CrisisAlertDeliveryFailed\n - channel = email\n - severity = page\n"
TWIN = HELD.replace(" - severity", " - failing = now\n - severity")


def test_mvp_039_an_alert_held_for_an_hour_is_quiet_once_its_failing_now_twin_is_over(clock):
    alert = "CrisisAlertDeliveryFailed"
    stack = AlertStack(_mail("m1", "FIRING", alert, text=f"Firing:\n{HELD}{TWIN}"), active=("ALERTS{} => 1 @[0]", ""))
    # the held alert is still firing, so the mail about the end of the twin says FIRING too
    clock.at(60, lambda: stack.mail.held.append(_mail("m2", "FIRING", alert, text=f"Firing:\n{HELD}Resolved:\n{TWIN}")))
    assert wait_alert_quiet(stack, alert, 300, failing_now=True) == {"m1", "m2"}
    assert clock.now() >= 60, "Alertmanager mails the next failure only after it mailed the end of the last one"
    assert stack.queries[0][-1] == 'ALERTS{alertname="CrisisAlertDeliveryFailed",failing="now"}'


def test_mvp_039_running_services_counts_only_running_containers(monkeypatch):
    rows = [{"Service": "alertmanager", "State": "restarting"}, {"Service": "prometheus", "State": "running"},
            {"Service": "migrate", "State": "exited"}]
    monkeypatch.setattr(e2e, "_ps", lambda config: rows)
    assert running_services(SimpleNamespace(config=None)) == {"prometheus"}


# ------------------------------------------------------------------------------------------------------ the suite

SUITE_TESTS = {
    "test_crisis_alert_delivery_failure_fires": ["CrisisAlertDeliveryFailed"],
    "test_single_crisis_turn_with_a_stalled_consumer_fires_crisis_consumer_stalled": ["CrisisConsumerStalled"],
    "test_notification_stopped_fires_service_not_ready_and_consumer_lag": ["ServiceNotReady", "NotificationConsumerLag"],
    "test_outbox_backlog_fires_when_kafka_is_down": ["CrisisOutboxBacklog"],
    "test_dlq_unresolved_alert_reaches_the_ops_mailbox": ["DLQUnresolved"],
}


LOST = ("[2026-12-23 04:00:00,000] ERROR Error when sending message to topic solace.safety with key: null, value: 8 bytes "
        "with error: (org.apache.kafka.clients.producer.internals.ErrorLoggingCallback)\n"
        "org.apache.kafka.common.errors.TimeoutException: Topic solace.safety not present in metadata after 60000 ms.\n")


def _suite():
    from tests.e2e import test_w1_crisis_alerting

    return test_w1_crisis_alerting


class SuiteStack:
    """Records what a test does; ``alerts`` are the ones that fire, ``text`` is the body of each mail. ``broker`` False:
    Kafka does not come back; then the producer exits 0 with an ERROR line, or 1 with ``--sync``, as the real one does."""

    def __init__(self, *, running=("alertmanager",), alerts=(), text="", broker=True, stderr="") -> None:
        self.config, self.not_live, self.log = SimpleNamespace(profile="dev"), frozenset(), []
        self.running, self.alerts, self.text = frozenset(running), alerts, text
        self.broker, self.stderr = broker, stderr
        act = lambda name: (lambda *services: self.log.append((name, *services)))      # noqa: E731
        self.fault = SimpleNamespace(**{n: act(n) for n in ("stop", "start", "pause", "unpause", "restart")})

    def compose(self, *args, **kwargs):
        if args[0] == "up":
            assert "--wait" in args and "--no-recreate" in args
            self.log.append(("wait_healthy", args[-1]))
            if not self.broker:
                raise ComposeError("docker compose up -d --wait exited 1")
        else:
            self.log.append(("produce", args[2]))
            if not self.broker and "--sync" in args[-1]:
                raise ComposeError("docker compose exec -T kafka exited 1")
        return SimpleNamespace(stdout="", stderr=self.stderr if self.broker else LOST, returncode=0)


@pytest.fixture
def suite(monkeypatch):
    module = _suite()
    faults = __import__("tests.e2e.test_w1_crisis_faults", fromlist=["x"])

    async def user(stack):
        stack.log.append(("user",))
        return SimpleNamespace(id="11111111-2222-4333-8444-555555555555", email="user-1@test.invalid", access_token="t")

    async def send(stack, sender, **kwargs):
        stack.log.append(("crisis",))
        return {}

    async def paged(stack, sender, address, **kwargs):
        stack.log.append(("paged", address))
        return {}

    def quiet(stack, name, timeout, *, service=None, failing_now=False):
        stack.log.append(("quiet", name, timeout, failing_now))
        return frozenset({f"old {name}"})

    def alert(stack, name, timeout, *, seen, service=None, contains=""):
        stack.log.append(("alert", name))
        assert seen == {f"old {name}"}, "the mails from before the fault must be ruled out"
        if name not in stack.alerts:
            raise TimeoutError(f"no {name} alert mail")
        return _mail("m", "FIRING", name, text=stack.text)

    monkeypatch.setattr(module, "make_user", user)
    monkeypatch.setattr(faults, "make_user", user)
    monkeypatch.setattr(faults, "provision_clinician", lambda stack, **kw: stack.log.append(("clinician", kw["email"].split("-")[0], kw["on_call"])))
    monkeypatch.setattr(faults, "wait_ready", lambda *a, **k: None)
    monkeypatch.setattr(module, "_send_crisis", send)
    monkeypatch.setattr(module, "_assert_paged_once", paged)
    monkeypatch.setattr(module, "running_services", lambda stack: stack.running)
    monkeypatch.setattr(module, "wait_alert_quiet", quiet)
    monkeypatch.setattr(module, "wait_for_alert", alert)
    return module


async def _failed_hop(test, stack) -> str | None:
    try:
        await test(stack)
    except HopFailure as exc:
        return exc.hop
    return None


def _steps(stack) -> list[str]:
    return [entry[0] for entry in stack.log if entry[0] != "quiet"]


def test_mvp_039_the_alerting_suite_has_these_tests_and_ends_with_the_dead_letter():
    # the bad message stays in the DLQ for the rest of the session, so its alert fires until the stack goes down
    names = [n for n, f in inspect.getmembers(_suite(), inspect.iscoroutinefunction) if n.startswith("test_")]
    assert sorted(names) == sorted(SUITE_TESTS)
    lines = {n: getattr(_suite(), n).__code__.co_firstlineno for n in names}
    assert max(lines, key=lines.get) == "test_dlq_unresolved_alert_reaches_the_ops_mailbox"


@pytest.mark.parametrize("name", SUITE_TESTS)
async def test_mvp_039_each_alerting_test_passes_only_with_its_alerts(suite, name):
    test, alerts = getattr(suite, name), SUITE_TESTS[name]
    assert await _failed_hop(test, SuiteStack(alerts=alerts)) is None
    assert await _failed_hop(test, SuiteStack(alerts=alerts, running=("prometheus",))) == "alertmanager_running"
    for missing in alerts:
        stack = SuiteStack(alerts=[a for a in alerts if a != missing])
        assert await _failed_hop(test, stack) == "alert_email"
        started = [entry[1:] for entry in stack.log if entry[0] in ("stop", "pause")]
        ended = [entry[1:] for entry in stack.log if entry[0] in ("start", "unpause")]
        assert started == ended, "the test left its fault behind"


@pytest.mark.parametrize("leak", ["user-1@test.invalid", "clin-000000000001@test.invalid",
                                  "11111111-2222-4333-8444-555555555555", "alive anymore"])
async def test_mvp_039_an_alert_mail_with_user_data_fails(suite, leak):
    name = "test_outbox_backlog_fires_when_kafka_is_down"
    stack = SuiteStack(alerts=SUITE_TESTS[name], text=f"Firing:\n - summary = {leak}\n")
    assert await _failed_hop(getattr(suite, name), stack) == "alert_email"


async def test_mvp_039_the_faults_come_before_the_message_and_the_page_after_the_repair(suite):
    stack = SuiteStack(alerts=["CrisisConsumerStalled"])
    await suite.test_single_crisis_turn_with_a_stalled_consumer_fires_crisis_consumer_stalled(stack)
    steps = _steps(stack)
    assert steps == ["user", "clinician", "pause", "crisis", "alert", "unpause", "paged"]

    stack = SuiteStack(alerts=["ServiceNotReady", "NotificationConsumerLag"])
    await suite.test_notification_stopped_fires_service_not_ready_and_consumer_lag(stack)
    steps = _steps(stack)
    assert steps == ["user"] * 11 + ["stop"] + ["crisis"] * 11 + ["alert", "alert", "start"]

    stack = SuiteStack(alerts=["CrisisAlertDeliveryFailed"])
    await suite.test_crisis_alert_delivery_failure_fires(stack)
    assert ("clinician", "reject", False) in stack.log, "a reject-* clinician on call would spoil every later test"


    stack = SuiteStack(alerts=["CrisisOutboxBacklog"])
    await suite.test_outbox_backlog_fires_when_kafka_is_down(stack)
    assert _steps(stack) == ["user", "stop", "crisis", "alert", "start", "wait_healthy"]

    stack = SuiteStack(alerts=["DLQUnresolved"])
    await suite.test_dlq_unresolved_alert_reaches_the_ops_mailbox(stack)
    assert _steps(stack) == ["wait_healthy", "produce", "alert"], "a broker that is still starting loses the message"


@pytest.mark.parametrize("alerts", [["CrisisOutboxBacklog"], []], ids=["passes", "fails"])
async def test_mvp_039_the_kafka_fault_ends_only_with_a_healthy_broker(suite, alerts):
    # every service can answer /ready while the broker is still down, so /ready does not prove the repair
    stack = SuiteStack(alerts=alerts, broker=False)
    assert await _failed_hop(suite.test_outbox_backlog_fires_when_kafka_is_down, stack) == "stack_restored"
    assert ("start", "kafka") in stack.log


@pytest.mark.parametrize("stack", [
    SuiteStack(broker=False),                               # the broker never comes back
    SuiteStack(alerts=["DLQUnresolved"], stderr=LOST),      # healthy broker, but the producer exits 0 without delivering
], ids=["no-broker", "lost"])
async def test_mvp_039_a_bad_message_that_never_arrived_fails_at_bad_message(suite, stack):
    assert await _failed_hop(suite.test_dlq_unresolved_alert_reaches_the_ops_mailbox, stack) == "bad_message"


async def test_mvp_039_the_producer_waits_for_the_broker_to_take_the_bad_message(suite, monkeypatch):
    stack, commands = SuiteStack(alerts=["DLQUnresolved"], stderr="[2026] WARN Error while fetching metadata\n"), []
    compose = stack.compose
    monkeypatch.setattr(stack, "compose", lambda *args, **kw: (commands.append(args[-1]), compose(*args, **kw))[1])
    assert await _failed_hop(suite.test_dlq_unresolved_alert_reaches_the_ops_mailbox, stack) is None, "a retry is no loss"
    # without --sync the console producer exits 0 also when the send failed
    assert "pipefail" in commands[-1] and " --sync" in commands[-1]


@pytest.mark.parametrize(("text", "failed"), [(f"Firing:\n{HELD}{TWIN}", None), (f"Firing:\n{HELD}", "alert_email")],
                         ids=["new-failure", "only-the-held-alert"])
async def test_mvp_039_an_earlier_failed_page_does_not_block_the_delivery_test(suite, clock, monkeypatch, text, failed):
    # CrisisAlertDeliveryFailed is held for an hour, so on a kept stack an earlier failure is still firing
    alert = "CrisisAlertDeliveryFailed"
    stack = SuiteStack()
    stack.mail = Mail(_mail("m1", "FIRING", alert, text=f"Firing:\n{HELD}Resolved:\n{TWIN}"))
    monkeypatch.setattr(stack, "compose", lambda *args, **kw: SimpleNamespace(
        stdout="" if 'failing="now"' in args[-1] else "ALERTS{} => 1 @[0]"))
    monkeypatch.setattr(suite, "wait_alert_quiet", wait_alert_quiet)
    monkeypatch.setattr(suite, "wait_for_alert", wait_for_alert)

    async def send(stack, user):
        stack.mail.held.append(_mail("m2", "FIRING", alert, text=text))

    monkeypatch.setattr(suite, "_send_crisis", send)
    assert await _failed_hop(suite.test_crisis_alert_delivery_failure_fires, stack) == failed


@pytest.mark.parametrize("name", SUITE_TESTS)
async def test_mvp_039_the_quiet_wait_is_longer_than_the_hold_of_each_alert(suite, name):
    stack = SuiteStack(alerts=SUITE_TESTS[name])
    await getattr(suite, name)(stack)
    waits = [entry[1:] for entry in stack.log if entry[0] == "quiet"]
    assert [alert for alert, _, _ in waits] == SUITE_TESTS[name]
    groups = yaml.safe_load((ROOT / "infrastructure/prometheus/rules/solace.yml").read_text(encoding="utf-8"))["groups"]
    seconds = {"s": 1, "m": 60, "h": 3600}
    for alert, timeout, failing_now in waits:
        rules = [r for g in groups for r in g["rules"] if r.get("alert") == alert
                 and (not failing_now or r["labels"].get("failing") == "now")]
        assert rules, f"no rule {alert} with this label"
        for rule in rules:      # how long it fires after the last failure: the hold, or the window of the expression
            spans = [rule.get("keep_firing_for", "0s"), *re.findall(r"\[(\d+[smh])\]", rule["expr"])]
            held = max(int(span[:-1]) * seconds[span[-1]] for span in spans)
            assert held + 60 + 2 * 15 < timeout, f"{alert} can fire for {held}s more, the test waits {timeout:g}s"


# --------------------------------------------------------------------------------------------------- the manifest


def test_mvp_039_alerting_entries_pin_the_observed_hop_and_cause():
    """Observed by WS-05.9 in a dev and a strict run. Any other failure at the hop, above all a lost Alertmanager, must
    FAIL instead of reading XFAIL."""
    entries, _ = load_manifest(DEFAULT_MANIFEST_DIR / MANIFEST_NAME)
    found = {e.test_id.rsplit("::", 1)[1]: e for e in entries if "::" in e.test_id and "test_w1_crisis_alerting.py" in e.test_id}
    # The dead-letter alert passes in both profiles since WS-13.8, so an entry for it would read as an early pass.
    assert set(found) == set(SUITE_TESTS) - {"test_dlq_unresolved_alert_reaches_the_ops_mailbox"}
    hop_name, cause = "rest_crisis_object", "AssertionError: chat: HTTP 422\nassert 422 == 200"
    for name, entry in found.items():
        assert (entry.expected_failing_hop, entry.profiles, entry.target_wave) == (hop_name, ("dev", "strict"), 1), name
        assert entry.cause and entry.cause_matches(cause), name
        assert "WS-" in entry.reason, name
        for other in ("AssertionError: chat: HTTP 500\nassert 500 == 200", "ConnectError: connection refused",
                      "AssertionError: an alert mail holds an address",
                      "ComposeError: docker compose exec -T kafka exited 1"):
            assert not entry.cause_matches(other), (name, other)
