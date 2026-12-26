"""The restart suite notices each way in which a container does not come back (no Docker: what ``docker inspect`` says is made up)."""
import json
import subprocess
from types import SimpleNamespace

import pytest

from tests.e2e import test_w3_restart as suite


def _state(**more):
    return {"id": "c1", "running": True, "started": "t0", "health": "healthy", "policy": "unless-stopped", "exit": 0} | more


BEFORE = {"alertmanager": _state(), "redis": _state(health=None)}
BACK = {service: state | {"started": "t1"} for service, state in BEFORE.items()}


def test_a_stack_that_is_back_is_not_blamed():
    assert suite._not_back(BEFORE, BACK) == [] and suite._unsteady(BACK, BACK) == []


@pytest.mark.parametrize("now, blamed", [
    ({"redis": BACK["redis"]}, "alertmanager: gone"),
    (BACK | {"alertmanager": _state(started="t1", running=False, exit=1)}, "alertmanager: not running, exit 1"),
    (BACK | {"alertmanager": _state(started="t1", health="starting")}, "alertmanager: starting"),
    (BACK | {"alertmanager": _state(started="t1", health="unhealthy")}, "alertmanager: unhealthy"),
    (BACK | {"alertmanager": _state()}, "alertmanager: was never restarted")],
    ids=["gone", "ended", "starting", "unhealthy", "untouched"])
def test_a_container_that_is_not_back_is_named(now, blamed):
    assert suite._not_back(BEFORE, now) == [blamed]


def test_a_crash_loop_that_looks_healthy_for_a_moment_is_named():
    assert suite._unsteady(BACK, BACK | {"redis": _state(started="t2", health=None)}) == ["redis"]
    assert suite._unsteady(BACK, {"redis": BACK["redis"]}) == ["alertmanager"]


def test_what_docker_says_is_read_right(monkeypatch):
    def one(service, oneoff="False", **state):
        return {"Id": f"id-{service}", "Config": {"Labels": {"com.docker.compose.service": service,
                                                              "com.docker.compose.oneoff": oneoff}},
                "HostConfig": {"RestartPolicy": {"Name": "no" if service == "migrate" else "unless-stopped"}},
                "State": {"Running": True, "Restarting": False, "StartedAt": "t0", "ExitCode": 0} | state}
    said = [one("redis"), one("alertmanager", Running=True, Restarting=True, ExitCode=1),
            one("user-service", Health={"Status": "starting"}), one("migrate", Running=False), one("migrate", oneoff="True")]
    monkeypatch.setattr(suite, "_docker", lambda *args, **_: json.dumps(said))
    stack = SimpleNamespace(compose=lambda *args, **_: subprocess.CompletedProcess(args, 0, stdout="a b c d e"))
    found = suite._containers(stack)
    assert {service: state["running"] for service, state in found.items()} == {
        "redis": True, "alertmanager": False, "user-service": True, "migrate": False}
    assert (found["redis"]["health"], found["user-service"]["health"], found["migrate"]["policy"]) == (None, "starting", "no")
