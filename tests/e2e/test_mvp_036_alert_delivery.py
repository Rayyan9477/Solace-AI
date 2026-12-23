"""MVP-036: stopping notification-service pages the ops mailbox via Prometheus -> Alertmanager -> SMTP, with no PHI
(WS-04.7; run on the e2e stack since WS-05.9; dev and strict profiles)."""
from __future__ import annotations

import re

import pytest

from solace_testing.e2e import wait_alert_quiet, wait_for_alert
from solace_testing.e2e_manifest import hop
from tests.e2e.test_w1_crisis_faults import _fault

pytestmark = [pytest.mark.e2e, pytest.mark.integration, pytest.mark.timeout(1200, func_only=True),
              pytest.mark.profile("dev", "strict")]

SERVICE = "notification-service"


def test_service_not_ready_reaches_mailpit(e2e_stack):
    with hop("alert_quiet"):
        seen = wait_alert_quiet(e2e_stack, "ServiceNotReady", 480, service=SERVICE)
    with _fault(e2e_stack, "stop", SERVICE), hop("alert_email"):
        mail = wait_for_alert(e2e_stack, "ServiceNotReady", 420, seen=seen, service=SERVICE)
        assert mail.subject.strip() == f"[Solace ALERT FIRING] ServiceNotReady {SERVICE}"
        assert SERVICE in mail.text
        emails = set(re.findall(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}", mail.text))
        assert emails <= {"ops-alerts@test.invalid", "alerts@test.invalid"}
