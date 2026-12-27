"""MVP-119: a notification-service that hangs (SIGSTOP) turns unhealthy, autoheal restarts it, and the operator gets a mail
(WS-04.13; dev and strict profiles)."""
from __future__ import annotations

import subprocess
import time

import pytest

from solace_testing.e2e import wait_alert_quiet, wait_for_alert, wait_ready, wait_scraped
from solace_testing.e2e_manifest import hop

pytestmark = [pytest.mark.e2e, pytest.mark.integration, pytest.mark.timeout(2400, func_only=True),
              pytest.mark.profile("dev", "strict")]

SERVICE = "notification-service"
ALERT = "ContainerUnhealthy"
# 3 failed checks (at most 20 s each) + autoheal's interval + the 60 s that a hung process does not use + a slow start
RECOVERY_S = 360
SCRAPED_S = 60       # Prometheus asks every 15 s


def _state(container: str) -> tuple[str, str]:
    """``(StartedAt, health)``. Not RestartCount: only the restart policy raises it, a restart through the API does not."""
    out = subprocess.run(["docker", "inspect", "-f", "{{.State.StartedAt}} {{.State.Health.Status}}", container],  # noqa: S603, S607
                         capture_output=True, text=True, timeout=60, check=True).stdout.split()
    return out[0], out[1]


def test_hung_service_is_restarted(e2e_stack):
    with hop("alert_quiet"):    # the alert of an earlier start lasts for 20 minutes
        seen = wait_alert_quiet(e2e_stack, ALERT, 1500, service=SERVICE)
    with hop("scraped"):
        wait_scraped(e2e_stack, SERVICE, SCRAPED_S)
    container = e2e_stack.compose("ps", "-q", SERVICE).stdout.strip()
    before, health = _state(container)
    assert health == "healthy"
    try:
        with hop("autoheal_restart"):
            e2e_stack.compose("kill", "-s", "SIGSTOP", SERVICE)
            deadline = time.monotonic() + RECOVERY_S
            while (state := _state(container))[0] == before or state[1] != "healthy":
                assert time.monotonic() < deadline, f"autoheal did not restart the hung container within {RECOVERY_S} s: {state}"
                time.sleep(5)
            wait_ready(e2e_stack, SERVICE, 120)
        # by its id: another stack on this host has a container of the same service
        assert f"({container[:12]}) found to be unhealthy" in e2e_stack.logs("autoheal")
        with hop("alert_email"):
            mail = wait_for_alert(e2e_stack, ALERT, 420, seen=seen, service=SERVICE)
            assert mail.subject.strip() == f"[Solace ALERT FIRING] {ALERT} {SERVICE}"
    finally:
        if _state(container)[0] == before:
            e2e_stack.compose("kill", "-s", "SIGCONT", SERVICE)     # never leave it hanging for the next test
