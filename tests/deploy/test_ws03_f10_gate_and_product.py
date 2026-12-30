"""WS-03.F10: the host has memory for one strict stack, so the release gate and the product keep each other out, in both directions.

A gate can still run when the workstation has long said GATE FAILED. The gate asks for the product in tests/e2e/test_release_gate.py."""
import re
import signal
import subprocess
import time

import pytest

from scripts.test import release_gate
from tests.deploy.conftest import REPO
from tests.deploy.test_host_scripts import Host

LOCK = "run/solace-release-gate.lock"


@pytest.fixture
def host(tmp_path):
    return Host(tmp_path / "host").rendered()


def _held(path):
    """Somebody holds the lock of the gate, as every program that the gate has started does."""
    # it waits for the lock: the look below holds it for a moment, and with -n the holder would then give up
    holder = subprocess.Popen(["flock", str(path), "sleep", "60"], start_new_session=True)  # noqa: S603, S607
    end = time.monotonic() + 10
    while subprocess.run(["flock", "-n", str(path), "true"], check=False).returncode == 0:  # noqa: S603, S607
        assert time.monotonic() < end
        time.sleep(0.05)
    return holder


def test_the_product_does_not_start_beside_a_gate(host):
    gate = _held(host.root / LOCK)
    try:
        done = host.run("first-start")
    finally:
        subprocess.run(["pkill", "-P", str(gate.pid)], check=False)  # noqa: S603, S607
        gate.wait(timeout=10)
    assert done.returncode == 1 and "a release gate runs on this host" in done.stderr and "When a gate was cut off" in done.stderr
    assert not [call for call in host.calls("docker") if re.search(r"compose (?:up|build)", call)]
    assert host.run("first-start").returncode == 0                      # and when it is gone, it starts


def test_no_gate_starts_while_the_product_is_being_started(host):
    """The build takes many minutes, in which the gate would see no running stack yet."""
    host.answer("^docker compose build", seconds=30)
    started = host.start("first-start")
    try:
        end = time.monotonic() + 20
        while not any("compose build" in call for call in host.calls()):
            assert time.monotonic() < end and started.poll() is None
            time.sleep(0.05)
        assert subprocess.run(["flock", "-n", str(host.root / LOCK), "true"], check=False).returncode == 1  # noqa: S603, S607
    finally:
        started.send_signal(signal.SIGTERM)
        subprocess.run(["pkill", "-g", str(started.pid)], check=False)  # noqa: S603, S607
        started.communicate(timeout=40)


def test_the_gate_looks_for_the_product_only_when_it_holds_the_lock():
    """The other way round, both could pass their look at the other one."""
    lines = release_gate.host_commands("0" * 40, "solace-staging-example", sha256="a" * 64, attempt="b" * 32)
    lock, look = (next(i for i, line in enumerate(lines) if text in line) for text in ("flock -n 9", "STACK=$("))
    assert lock < look and f"/{LOCK}" in lines[lock - 1]


def test_who_starts_the_product_by_hand_looks_for_a_gate_too():
    guide = (REPO / "infrastructure/aws-staging/DEPLOY.md").read_text(encoding="utf-8")
    start = guide.split("\n### 6.5 Start\n", 1)[1].split("\n### ", 1)[0]
    first = start.split("docker compose up -d", 1)[0]
    assert "deploy.md#when-a-gate-was-cut-off" in first


# --- what a gate leaves behind when the host starts again in the middle --------------------------------------------

#: id, compose project, image, name: as the listing of release_gate.CLEAN_UP asks for them
OF_A_GATE = ("a1|solace-e2e-a|solace/safety-service:gate-0123456|solace-e2e-a-safety-service-1", "a2|solace-e2e-ap|apache/kafka:4|solace-e2e-ap-kafka-1",
             "a3|solace-deploytest-7|postgres:16|solace-deploytest-7-postgres-1", "a4||solace/pg-backup:gate-0123456|quiet_name", "a5||redis:7|solace-e2e-redis")
OF_THE_PRODUCT = ("b1|solace|solace/safety-service:r7|solace-safety-service-1", "b2|solace-drill|solace/pg-backup:solace-drill|solace-drill-postgres-1",
                  "b3|solace|solace/user-service:gate-0123456|solace-user-service-1", "b4||solace/sops-tools|quiet_tools", "b5|other|redis:7|other-redis-1")
LISTING = "^docker ps --format"


def _part_about_a_cut_off_gate():
    text = (REPO / "docs/runbooks/deploy.md").read_text(encoding="utf-8")
    return text.split("\n### When a gate was cut off\n", 1)[1].split("\n## ", 1)[0]


@pytest.mark.parametrize("left", OF_A_GATE, ids=lambda line: line.split("|")[3])
def test_the_product_does_not_start_beside_what_a_gate_left(host, left):
    """After a reboot nobody holds the lock, and the containers of the gate come back by themselves (restart: unless-stopped)."""
    done = host.answer(LISTING, "\n".join([*OF_THE_PRODUCT, left]) + "\n").run("first-start")
    assert done.returncode == 1 and "STOP: an earlier release gate left containers" in done.stderr and "When a gate was cut off" in done.stderr
    assert left.split("|")[3] in done.stderr and not [line for line in OF_THE_PRODUCT if line.split("|")[3] in done.stderr]
    assert not [call for call in host.calls("docker") if re.search(r"compose (?:up|build)|\brm\b", call)]


def test_the_product_starts_beside_what_is_not_of_a_gate(host):
    done = host.answer(LISTING, "\n".join(OF_THE_PRODUCT) + "\n").run("first-start")
    assert done.returncode == 0, done.stderr
    assert [call for call in host.calls("docker") if re.search(LISTING, call)]


def test_nothing_starts_when_docker_does_not_say_what_a_gate_left(host):
    done = host.answer(LISTING, code=1).run("first-start")
    assert done.returncode == 1 and "docker does not answer" in done.stderr
    assert not [call for call in host.calls("docker") if re.search(r"compose (?:up|build)", call)]


def test_a_running_product_gets_its_heartbeat_also_beside_what_a_gate_left(host):
    """Nothing is started then, and the users are on it: somebody outside has to watch it."""
    host.answer(LISTING, OF_A_GATE[0] + "\n").answer("^docker compose ps -a -q ", "0123\n")
    done = host.run("first-start")
    assert done.returncode == 1 and "the stack runs" in done.stderr
    assert [call for call in host.calls("systemctl") if "solace-heartbeat.timer" in call]


def test_the_host_looks_for_what_the_gate_removes():
    script = (REPO / "deploy/host/solace-host.sh").read_text(encoding="utf-8")
    listing = re.search(r"docker ps --format (\'.*?\' \| awk -F\'\|\' \'.*?) \{print \$4\}\'", script)[1]
    assert [line for line in release_gate.CLEAN_UP if listing in line]


def test_the_page_shows_what_is_left_and_removes_it_before_the_product_starts(host):
    part = _part_about_a_cut_off_gate()
    look, = (b for b in re.findall(r"^```bash\n(.*?)^```$", part, re.M | re.S) if "{print $4}" in b)
    env = host.answer(LISTING, "\n".join([*OF_THE_PRODUCT, *OF_A_GATE]) + "\n").env()
    shown = subprocess.run(["bash"], input=look.replace("/run/", f"{host.root}/run/"), text=True, capture_output=True,  # noqa: S603, S607
                           timeout=30, check=True, env=env).stdout.splitlines()
    assert shown == ["no gate runs", *(line.split("|")[3] for line in OF_A_GATE)]
    words = " ".join(part.split())
    assert "Remove what is left before you start the product" in words and words.index("Remove what is left before") < words.index("pkill")
