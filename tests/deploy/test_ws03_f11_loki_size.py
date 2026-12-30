"""WS-03.F11: Loki deletes by age only, so a loud month could fill the disk of the database. ``keep-size.sh`` starts it and
shortens that age while the volume is too large: the oldest lines go, and the newest, which an alert may need, are never refused."""
import base64
import json
import os
import re
import secrets
import shutil
import signal
import subprocess
import time

import pytest
import yaml

from solace_testing.realinfra import load_compose_yaml
from tests.deploy.conftest import REPO, _scrubbed_env

SCRIPT = REPO / "infrastructure/grafana/loki/keep-size.sh"
CONFIG = REPO / "infrastructure/grafana/loki/loki-config.yml"
SERVICE = load_compose_yaml((REPO / "docker-compose.observability.yml").read_text(encoding="utf-8"))["services"]["loki"]
MB, DAY = 2**20, 86400
LIMITS = "/tmp/limits.yml"  # noqa: S108 - in the container


def _hours(limits):
    [(tenant, values)] = yaml.safe_load(limits)["overrides"].items()
    assert tenant == "fake" and set(values) == {"retention_period"}      # the only tenant, and nothing else is changed
    return int(re.fullmatch(r"(\d+)h", values["retention_period"])[1])


def _run(tmp_path, chunks, keep_mb, *, other_mb=0):
    """What the script gives Loki for ``chunks``, a list of (age in days, MB)."""
    data, limits = tmp_path / "loki", tmp_path / "limits.yml"
    folder = data / "chunks/fake/abc"
    folder.mkdir(parents=True)
    for number, (age, size) in enumerate(chunks):
        file = folder / f"{number}"
        file.write_bytes(os.urandom(size * MB))
        os.utime(file, (time.time() - age * DAY,) * 2)
    if other_mb:
        (data / "wal").mkdir()
        (data / "wal/000").write_bytes(os.urandom(other_mb * MB))
    stub = tmp_path / "bin"
    stub.mkdir()
    (stub / "loki").write_text(f'#!/bin/sh\necho "loki $*"; cat "{limits}"\n', encoding="utf-8")
    (stub / "loki").chmod(0o755)
    # its loop is a child that outlives this short Loki, so the group is ended below
    process = subprocess.Popen(["sh", str(SCRIPT), "-config.file=x"], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,  # noqa: S603, S607
                               start_new_session=True, env=_scrubbed_env() | {
                                   "PATH": f"{stub}:{os.environ['PATH']}", "LOKI_DATA": str(data), "LOKI_LIMITS": str(limits),
                                   "LOKI_KEEP_MB": str(keep_mb)})
    try:
        process.wait(timeout=30)
    finally:
        os.killpg(process.pid, signal.SIGKILL)
    out, _ = process.communicate(timeout=30)
    called, _, text = out.partition(f"loki -runtime-config.file={limits} -config.file=x\n")
    assert text, out
    return _hours(text), called


def test_a_small_volume_keeps_its_31_days(tmp_path):
    hours, said = _run(tmp_path, [(0.1, 1), (20, 1), (30.5, 1)], 10)
    assert f"{hours}h" == yaml.safe_load(CONFIG.read_text(encoding="utf-8"))["limits_config"]["retention_period"] == "744h"
    assert said == ""


def test_a_volume_without_a_line_starts_too(tmp_path):
    assert _run(tmp_path, [], 10)[0] == 744


@pytest.mark.parametrize("keep,days", [(10, 31), (8, 25), (5, 10), (3, 3), (1, 1)])
def test_the_oldest_days_go_until_the_rest_fits(tmp_path, keep, days):
    # 1 MB of today, and 2 MB that are 1, 3, 10 and 25 days old
    hours, said = _run(tmp_path, [(0.1, 1), (1.1, 2), (3.1, 2), (10.1, 2), (25.1, 2)], keep)
    assert hours == days * 24
    assert (f"{days} days" in said) == (days < 31), said


def test_what_is_no_line_counts_too(tmp_path):
    """The log of Loki itself and its index cannot be deleted by age, so they leave less room for lines."""
    assert _run(tmp_path, [(0.1, 1), (5.1, 2)], 5, other_mb=3)[0] == 5 * 24


def test_a_loki_that_runs_gets_a_new_age_when_its_volume_grows(tmp_path):
    """Loki runs for months, so what counts is the look every 10 minutes, not the one at the start."""
    data, limits, asked = tmp_path / "loki", tmp_path / "limits.yml", tmp_path / "asked"
    folder, stub = data / "chunks/fake/abc", tmp_path / "bin"
    folder.mkdir(parents=True)
    stub.mkdir()

    def add(age, size):
        file = folder / f"{age}"
        file.write_bytes(os.urandom(size * MB))
        os.utime(file, (time.time() - age * DAY,) * 2)

    def wait(hours):
        end = time.monotonic() + 30
        while _hours(limits.read_text(encoding="utf-8")) != hours:
            assert time.monotonic() < end and process.poll() is None, limits.read_text(encoding="utf-8")
            time.sleep(0.1)

    # a Loki that stays, and a `sleep` that writes down how long it was asked for
    real = shutil.which("sleep")
    (stub / "loki").write_text(f"#!/bin/sh\necho loki; exec {real} 120\n", encoding="utf-8")
    (stub / "sleep").write_text(f'#!/bin/sh\necho "$1" >>"{asked}"; exec {real} 0.2\n', encoding="utf-8")
    for name in ("loki", "sleep"):
        (stub / name).chmod(0o755)
    add(0.1, 1)
    add(20.1, 2)
    process = subprocess.Popen(["sh", str(SCRIPT)], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, start_new_session=True,  # noqa: S603, S607
                               env=_scrubbed_env() | {"PATH": f"{stub}:{os.environ['PATH']}", "LOKI_DATA": str(data),
                                                      "LOKI_LIMITS": str(limits), "LOKI_KEEP_MB": "5"})
    try:
        assert process.stdout.readline() == "loki\n"       # it began with room for everything
        wait(744)
        add(3.1, 3)
        wait(20 * 24)
        add(1.1, 3)
        wait(3 * 24)
        for age in (1.1, 3.1):
            (folder / f"{age}").unlink()
        wait(744)                                          # and longer again when there is room
    finally:
        os.killpg(process.pid, signal.SIGKILL)
        out, _ = process.communicate(timeout=30)
    assert re.findall(r"(\d+) days fit", out) == ["20", "3", "31"], out       # once for each change
    assert set(asked.read_text(encoding="utf-8").split()) == {"600"}


def test_loki_runs_through_the_script_in_every_profile():
    assert SERVICE["entrypoint"] == ["/bin/sh", "/etc/loki/keep-size.sh"] and SERVICE["command"] == ["-config.file=/etc/loki/loki-config.yml"]
    assert "./infrastructure/grafana/loki/keep-size.sh:/etc/loki/keep-size.sh:ro" in SERVICE["volumes"]
    assert int(SERVICE["environment"]["LOKI_KEEP_MB"]) >= 1000 and "LOKI_LOOK_EVERY" not in SERVICE["environment"]
    assert "744h" in CONFIG.read_text(encoding="utf-8")


def _docker(*args, check=True, **more):
    out = subprocess.run(["docker", *args], capture_output=True, text=True, timeout=120, check=False, **more)  # noqa: S603, S607
    assert not check or out.returncode == 0, out.stderr[-1500:]
    return out.stdout


def _logs(name):
    return subprocess.run(["docker", "logs", "--tail", "20", name], stdout=subprocess.PIPE, stderr=subprocess.STDOUT,  # noqa: S603, S607
                          text=True, timeout=60, check=False).stdout


@pytest.mark.integration
@pytest.mark.realinfra
def test_a_real_loki_deletes_its_oldest_lines_when_the_volume_is_too_large():
    name = f"ws03f11-loki-{secrets.token_hex(4)}"
    marks = {"old": time.time() - 5 * DAY, "new": time.time() - 60}

    def start():
        _docker("run", "-d", "--name", name, "--user", SERVICE["user"], "--read-only", "--cap-drop", "ALL", "--network", "none",
                "--tmpfs", "/tmp", "-v", f"{name}:/loki",  # noqa: S108
                "--mount", f"type=bind,src={SCRIPT},dst=/etc/loki/keep-size.sh,readonly",
                "--mount", f"type=bind,src={CONFIG},dst=/etc/loki/loki-config.yml,readonly",
                "--mount", f"type=bind,src={CONFIG.parent / 'rules'},dst=/etc/loki/rules/fake,readonly",
                "-e", "LOKI_KEEP_MB=60", "-e", "LOKI_LOOK_EVERY=2", "--entrypoint", "/bin/sh", SERVICE["image"],
                "/etc/loki/keep-size.sh", *SERVICE["command"], "-compactor.compaction-interval=5s",
                "-compactor.retention-delete-delay=1s", "-runtime-config.reload-period=1s")
        wait("ready", lambda: "ready" in get("/ready"))

    def get(path):
        return _docker("exec", name, "wget", "-q", "-O", "-", f"http://127.0.0.1:3100{path}", check=False)

    def wait(what, probe, timeout=240):
        end = time.monotonic() + timeout
        while not probe():
            assert time.monotonic() < end, f"{what}: {_logs(name)}"
            time.sleep(1)

    def found(mark):
        at = int(marks[mark])
        answer = get(f"/loki/api/v1/query_range?query=%7Bservice%3D%22{mark}%22%7D&limit=5000&start={at - 3600}&end={at + 3600}")
        return sum(len(s["values"]) for s in json.loads(answer)["data"]["result"]) if answer else None

    def chunks():
        """The files of lines, each with the time of its first line, which is in its name."""
        files = _docker("exec", name, "find", "/loki/chunks/fake", "-type", "f").split()
        return {f: int(base64.b64decode(f.rsplit("/", 1)[1]).split(b":")[0], 16) / 1000 for f in files}

    try:
        start()
        for mark, at in marks.items():
            for batch in range(10):         # 2.5 MB that cannot be compressed
                values = [[str(int((at + batch + i / 1000) * 1e9)), secrets.token_urlsafe(48_000)] for i in range(4)]
                body = json.dumps({"streams": [{"stream": {"service": mark, "container": "synthetic"}, "values": values}]})
                _docker("exec", "-i", name, "sh", "-c", "cat >/tmp/body && wget -q -O - --header 'Content-Type: application/json' "
                        "--post-file /tmp/body http://127.0.0.1:3100/loki/api/v1/push", input=body)
        _docker("exec", name, "wget", "-q", "-O", "-", "--post-data", "", "http://127.0.0.1:3100/flush")
        # Loki hands its index over every 15 minutes and when it starts; only then can a line be found and be deleted
        _docker("restart", name)
        wait("both can be found", lambda: (found("old"), found("new")) == (40, 40))
        time.sleep(15)                      # three rounds of the retention: with room enough everything stays
        assert (found("old"), found("new")) == (40, 40) and _hours(_docker("exec", name, "cat", LIMITS)) == 744
        # a file of lines is as old as the time at which it was written: these were written now, so the old ones are set back
        old = [file for file, at in chunks().items() if at < time.time() - DAY]
        assert old and len(old) < len(chunks())
        _docker("exec", name, "touch", "-t", time.strftime("%Y%m%d%H%M", time.gmtime(marks["old"])), *old)

        # the volume grows while Loki runs: only the look every LOKI_LOOK_EVERY can see that, and this Loki has to read the limit again
        began = _docker("inspect", "--format", "{{.State.StartedAt}}", name)
        _docker("exec", name, "dd", "if=/dev/urandom", "of=/loki/grown", "bs=1M", "count=60")
        wait("the old files go", lambda: not {*old} & {*chunks()})
        # what has grown leaves no room at all, and one day is the least
        assert _hours(_docker("exec", name, "cat", LIMITS)) == 24
        assert _docker("inspect", "--format", "{{.State.StartedAt}}", name) == began
        # Loki still has the lines and the index in its memory, and a query can still get them there
        _docker("restart", name)
        wait("the new lines can be found", lambda: found("new") == 40)
        assert not found("old")
        # only the age was changed: nobody may delete lines by request
        assert "deletion_mode: disabled" in get("/config")
    finally:
        _docker("rm", "-f", "-v", name, check=False)
        _docker("volume", "rm", "-f", name, check=False)
