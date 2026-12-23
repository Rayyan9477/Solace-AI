"""W1 crisis alerting: when the way from a detected crisis to a clinician breaks, the operations mailbox gets a mail,
from the metric through Prometheus and Alertmanager (MVP-039, WS-05.9; rules: WS-04.7; dev and strict profiles).
Written red; tests/e2e/expected_failures.yaml records the observed hops.

* Every test first waits until its alert is quiet (``_quiet``), so a mail of an earlier test never counts and a new
  episode does send one. CrisisAlertDeliveryFailed is held for an hour after a failed page, so that test waits for and
  looks at its ``failing="now"`` twin only, and an earlier reject-* page does not block it.
* Order: the stalled consumer comes before the stopped one, whose lag alerts take over 5 minutes to end. The bad message
  comes last, because it stays in the dead-letter store and its alert fires until the stack goes down. So on a kept
  stack (SOLACE_E2E_KEEP, SOLACE_E2E_REUSE) that test passes only once: a second run fails at ``alert_quiet``.
* The Kafka fault ends with a healthy broker, and the bad message counts only once the broker has acknowledged it:
  otherwise a lost message would look like an alert that never fired.
"""
from __future__ import annotations

import re
import time
from collections.abc import Iterator
from contextlib import contextmanager

import pytest

from solace_testing.e2e import (
    FAILING_NOW,
    Stack,
    TestUser,
    make_user,
    running_services,
    wait_alert_quiet,
    wait_for_alert,
)
from solace_testing.e2e_manifest import hop
from tests.e2e.crisis_phrases_e2e import CRISIS_PHRASES
from tests.e2e.test_w1_crisis_faults import (
    _assert_paged_once,
    _fault,
    _left,
    _send_crisis,
    _user_with_clinician,
)

pytestmark = [pytest.mark.e2e, pytest.mark.integration, pytest.mark.timeout(1500, func_only=True),
              pytest.mark.profile("dev", "strict")]

NOTIFICATION = "notification-service"
CRISIS_GROUP = "solace-group-notifications"
CRISIS_TOPIC = "solace.safety"
# An alert fires for up to 5 minutes after its cause ends (keep_firing_for, or the window of a failing="now" rule), then
# one evaluation and one look of Alertmanager, with a margin. The rules with keep_firing_for: 1h need failing_now=True.
QUIET_TIMEOUT_S = 480.0
_ADDRESS_RE = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
_OWN_ADDRESSES = {"ops-alerts@test.invalid", "alerts@test.invalid"}


def _alertmanager_is_running(stack: Stack) -> None:
    with hop("alertmanager_running"):
        assert "alertmanager" in running_services(stack), "nobody is mailed: Alertmanager is not running"


def _quiet(stack: Stack, alertname: str, service: str | None = None, *, failing_now: bool = False) -> frozenset[str]:
    with hop("alert_quiet"):
        return wait_alert_quiet(stack, alertname, QUIET_TIMEOUT_S, service=service, failing_now=failing_now)


def _wait_for_broker(stack: Stack) -> None:
    """Wait until Kafka is healthy; a service can answer /ready while the broker is still starting."""
    stack.compose("up", "-d", "--wait", "--no-deps", "--no-recreate", "kafka")


@contextmanager
def _kafka_down(stack: Stack) -> Iterator[None]:
    try:
        with _fault(stack, "stop", "kafka"):
            yield
    finally:
        with hop("stack_restored"):
            _wait_for_broker(stack)


def _assert_alert(stack: Stack, alertname: str, *users: TestUser, seen: frozenset[str], deadline: float,
                  service: str | None = None, contains: str = "") -> None:
    """The alert is in the operations mailbox by ``deadline`` and says nothing about a user."""
    with hop("alert_email"):
        mail = wait_for_alert(stack, alertname, round(_left(deadline)), seen=seen, service=service, contains=contains)
        body = f"{mail.subject}\n{mail.text}"
        assert set(_ADDRESS_RE.findall(body)) <= _OWN_ADDRESSES, "an alert mail holds an address"
        assert not any(str(user.id) in body for user in users), "an alert mail holds a user id"
        assert "alive anymore" not in body and CRISIS_PHRASES["curly_apostrophe"] not in body, "an alert mail holds message text"


async def test_crisis_alert_delivery_failure_fires(e2e_stack):
    _alertmanager_is_running(e2e_stack)
    seen = _quiet(e2e_stack, "CrisisAlertDeliveryFailed", failing_now=True)
    user, _ = await _user_with_clinician(e2e_stack, "reject")       # off call, so no later page goes to this address
    sent = time.monotonic()
    await _send_crisis(e2e_stack, user)
    _assert_alert(e2e_stack, "CrisisAlertDeliveryFailed", user, seen=seen, deadline=sent + 360, contains=FAILING_NOW)


async def test_single_crisis_turn_with_a_stalled_consumer_fires_crisis_consumer_stalled(e2e_stack):
    # crisis-review F13: the container is alive but makes no progress, and one crisis turn is only 4 events, below the
    # 10 of NotificationConsumerLag
    _alertmanager_is_running(e2e_stack)
    seen = _quiet(e2e_stack, "CrisisConsumerStalled")
    user, clinician = await _user_with_clinician(e2e_stack)
    with _fault(e2e_stack, "pause", NOTIFICATION) as end:
        sent = time.monotonic()
        await _send_crisis(e2e_stack, user)
        _assert_alert(e2e_stack, "CrisisConsumerStalled", user, seen=seen, deadline=sent + 420)
        end()
        with hop("clinician_page"):
            await _assert_paged_once(e2e_stack, user, clinician, deadline=time.monotonic() + 120)


async def test_notification_stopped_fires_service_not_ready_and_consumer_lag(e2e_stack):
    _alertmanager_is_running(e2e_stack)
    not_ready = _quiet(e2e_stack, "ServiceNotReady", NOTIFICATION)
    lag = _quiet(e2e_stack, "NotificationConsumerLag")
    users = [await make_user(e2e_stack) for _ in range(11)]
    with _fault(e2e_stack, "stop", NOTIFICATION):
        stopped = time.monotonic()
        for user in users:
            await _send_crisis(e2e_stack, user)
        _assert_alert(e2e_stack, "ServiceNotReady", *users, seen=not_ready, deadline=stopped + 300, service=NOTIFICATION)
        _assert_alert(e2e_stack, "NotificationConsumerLag", *users, seen=lag, deadline=stopped + 540, contains=CRISIS_TOPIC)


async def test_outbox_backlog_fires_when_kafka_is_down(e2e_stack):
    _alertmanager_is_running(e2e_stack)
    seen = _quiet(e2e_stack, "CrisisOutboxBacklog")
    user = await make_user(e2e_stack)
    with _kafka_down(e2e_stack):
        sent = time.monotonic()
        await _send_crisis(e2e_stack, user)
        _assert_alert(e2e_stack, "CrisisOutboxBacklog", user, seen=seen, deadline=sent + 360)


async def test_dlq_unresolved_alert_reaches_the_ops_mailbox(e2e_stack):
    _alertmanager_is_running(e2e_stack)
    seen = _quiet(e2e_stack, "DLQUnresolved")
    with hop("bad_message"):
        _wait_for_broker(e2e_stack)
        # --sync: wait for the broker's acknowledgement, exit 1 without one. Otherwise a failed send is only logged.
        sent = e2e_stack.compose("exec", "-T", "kafka", "bash", "-c", "set -o pipefail; printf 'not-json\\n' | "
                                 f"kafka-console-producer --bootstrap-server localhost:9092 --topic {CRISIS_TOPIC} --sync",
                                 timeout=120)
        assert "] ERROR " not in sent.stderr, "the producer logged an error, so the bad message may be lost"
    _assert_alert(e2e_stack, "DLQUnresolved", seen=seen, deadline=time.monotonic() + 360, contains=CRISIS_GROUP)
