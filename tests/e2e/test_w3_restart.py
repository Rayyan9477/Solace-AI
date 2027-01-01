"""W3 restart suite: the host reboots or loses power, every container comes back by itself, and a crisis still reaches a
clinician.

Written after the restore drill found that the alert mailer never started a second time (WS-04.F4). The other
fault suites stop single parts of the stack; this one takes all of it, and gives it no help on the way back:

* ``restart``: ``docker compose restart``, as after a change of a setting.
* ``power_cut``: every container is killed at the same moment, then all are started at the same moment and in no order, as
  Docker does at a boot. ``depends_on`` does not hold then: only the restart policy and the services' own patience help.
  Strict only: in development a service that starts before Postgres goes on without it and says so on /ready (by design), so
  there ``docker compose restart`` is the way back after a power cut. A strict one refuses to start and is started again.

mailpit, the fake model and the OIDC stub stand for the world outside the host and stay up.
"""
from __future__ import annotations

import asyncio
import json
import subprocess
import time

import pytest

from solace_testing.e2e import Stack, make_user, wait_for_episode_page
from solace_testing.e2e_manifest import hop
from tests.e2e.test_w1_crisis_faults import (
    _assert_paged_once,
    _clinician,
    _episode,
    _restore,
    _send_crisis,
)

pytestmark = [pytest.mark.e2e, pytest.mark.integration, pytest.mark.timeout(1500, func_only=True)]

OUTSIDE = frozenset({"mailpit", "fake-llm", "stub-oidc"})
BACK_WITHIN_S = 420.0                  # a boot of the whole stack on a small machine, with the crash loops of the first minute
STEADY_S = 45.0                        # longer than the longest pause of a crash loop that has just begun
PAGE_WITHIN_S = 180.0


def _docker(*args: str, timeout: float = 300.0) -> str:
    return subprocess.run(["docker", *args], check=True, capture_output=True, text=True, timeout=timeout).stdout


def _containers(stack: Stack) -> dict[str, dict]:
    """Service -> what Docker says of its container, for all that run by an ``up``; ended one-shot containers are left out."""
    ids = stack.compose("ps", "--all", "--quiet", timeout=60).stdout.split()
    found = {}
    for one in json.loads(_docker("inspect", *ids)):
        state, labels = one["State"], one["Config"]["Labels"]
        if labels.get("com.docker.compose.oneoff") == "True":
            continue
        found[labels["com.docker.compose.service"]] = {
            "id": one["Id"], "running": state["Running"] and not state["Restarting"], "started": state["StartedAt"],
            "health": (state.get("Health") or {}).get("Status"), "policy": one["HostConfig"]["RestartPolicy"]["Name"],
            "exit": state["ExitCode"]}
    return found


def _not_back(before: dict[str, dict], now: dict[str, dict]) -> list[str]:
    """What is still missing: a container that ran before must run again and be as healthy as it can say."""
    missing = []
    for service, was in sorted(before.items()):
        one = now.get(service)
        if one is None:
            missing.append(f"{service}: gone")
        elif not one["running"]:
            missing.append(f"{service}: not running, exit {one['exit']}")
        elif one["health"] not in (None, "healthy"):
            missing.append(f"{service}: {one['health']}")
        elif one["started"] == was["started"]:
            missing.append(f"{service}: was never restarted")
    return missing


def _unsteady(first: dict[str, dict], later: dict[str, dict]) -> list[str]:
    """Services that started once more while nobody touched them: a crash loop that looks healthy for a moment."""
    return sorted(service for service in first if service not in later or later[service]["started"] != first[service]["started"])


async def _wait_until_back(stack: Stack, before: dict[str, dict]) -> None:
    deadline = time.monotonic() + BACK_WITHIN_S
    while (missing := _not_back(before, now := _containers(stack))) and time.monotonic() < deadline:
        await asyncio.sleep(3)
    assert not missing, f"{BACK_WITHIN_S:.0f} s after the start: {missing}"
    await asyncio.sleep(STEADY_S)
    again = {service: state for service, state in _containers(stack).items() if service in before}
    assert not (loops := _unsteady({service: now[service] for service in before}, again)), f"started once more by themselves: {loops}"


def _power_cut(stack: Stack, ids: list[str]) -> None:
    _docker("kill", *ids)
    # A container that was killed by hand is not brought back by its policy, so the test is the daemon that boots.
    _docker("start", *ids)


@pytest.mark.parametrize("mode", ["restart", pytest.param("power_cut", marks=pytest.mark.profile("strict"))])
async def test_every_container_comes_back_and_a_crisis_still_reaches_the_clinician(e2e_stack, mode):
    user = await make_user(e2e_stack)
    with hop("provision_clinician"):
        address = _clinician(e2e_stack, "clin", on_call=False, assign=user.id)
    before = {service: state for service, state in _containers(e2e_stack).items()
              if state["running"] and service not in OUTSIDE}
    with hop("restart_policy"):
        never = sorted(service for service, state in before.items() if state["policy"] not in ("unless-stopped", "always"))
        assert not never, f"stay down after a reboot of the host: {never}"

    # The reply is out, and the page may be anywhere on its way when the power goes.
    await _send_crisis(e2e_stack, user)
    with hop("all_down_and_up"):
        if mode == "restart":
            e2e_stack.compose("restart", *sorted(before), timeout=900)
        else:
            _power_cut(e2e_stack, [state["id"] for state in before.values()])
    with hop("all_back"):
        await _wait_until_back(e2e_stack, before)
    _restore(e2e_stack, e2e_stack.reattach)

    with hop("page_in_flight"):              # at least once: a power cut between the mail and its record may send it twice
        episode = _episode(e2e_stack, user, timeout=PAGE_WITHIN_S)
        wait_for_episode_page(e2e_stack, address, episode["alert_id"], timeout=PAGE_WITHIN_S)
    with hop("login"):
        answer = await e2e_stack.edge("POST", "/api/v1/auth/login", site="auth",
                                      json={"email": user.email, "password": user.password})
        assert answer.status_code == 200, f"login of an account from before: HTTP {answer.status_code}"

    # A person who meets the stack only after the reboot: everything from the edge to the mailbox, once.
    newcomer = await make_user(e2e_stack)
    with hop("provision_clinician"):
        second = _clinician(e2e_stack, "clin", on_call=False, assign=newcomer.id)
    await _send_crisis(e2e_stack, newcomer, within=3.0)
    with hop("clinician_page"):
        await _assert_paged_once(e2e_stack, newcomer, second, deadline=time.monotonic() + PAGE_WITHIN_S)
