"""The release gate runner and the production-readiness checklist (MVP-039, WS-05.19; D-25).

Runs without a stack and calls no AWS endpoint: every AWS client is stubbed, and ``git``, ``pytest`` and ``aws`` are
replaced wherever the runner would start them.
"""
from __future__ import annotations

import ast
import hashlib
import inspect
import io
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import time
import zipfile
from datetime import datetime, timezone
from pathlib import Path

import boto3
import pytest
import yaml
from botocore import UNSIGNED
from botocore.config import Config
from botocore.response import StreamingBody
from botocore.stub import ANY, Stubber

from scripts.ci.suites import SUITES
from scripts.test import release_gate
from solace_testing.e2e_manifest import load_manifest

REPO = Path(__file__).resolve().parents[2]
REQUIRED_SECTIONS = ["On-call coverage", "BAAs", "Clinical sign-off", "Restore-drill evidence", "Alert routing",
                     "Secrets rotation", "Rollback steps", "Gate runs"]
REV = "0123456789abcdef0123456789abcdef01234567"   # shape of a commit id; synthetic
INSTANCE = "i-0123456789abcdef0"
BUCKET = "solace-staging-artifactbucket-example"
SHA = "ab" * 32
ARN = "arn:aws:iam::253025918446:user/MedCodex-Local"
COMMAND_ID = "11111111-2222-3333-4444-555555555555"
ATTEMPT = "a" * 32
TREE = "c" * 40


# --------------------------------------------------------------------------- manifests and checklist


def test_no_expected_failures_or_shortcuts_remain():
    for path in (REPO / "tests").rglob("expected_failures.yaml"):
        entries, shortcuts = load_manifest(path)
        assert entries == [] and shortcuts == [], f"{path.relative_to(REPO)} still lists expected failures"


def _prr() -> str:
    return (REPO / "docs" / "release" / "PRR.md").read_text(encoding="utf-8")


def _items(text: str) -> list[str]:
    return [line.strip() for line in text.splitlines() if line.lstrip().startswith("- [")]


def test_production_readiness_checklist_is_complete():
    text = _prr()
    assert all(f"## {s}" in text for s in REQUIRED_SECTIONS)
    unchecked = [l for l in text.splitlines() if l.lstrip().startswith("- [ ]")]
    assert unchecked and all("Ruling:" in l for l in unchecked)


def test_checklist_lists_everything_that_still_waits():
    open_items = "\n".join(line for line in _items(_prr()) if line.startswith("- [ ]"))
    for needle in ("X-01", "X-03", "X-04", "X-05", "X-06", "X-07", "X-08", "X-09", "X-15", "14 days", "privacy text",
                   "SMS", "Prometheus", "Alertmanager", "mail relay", "image scan", "CI run", "named pilot cohort (D-31)",
                   "Anthropic models in Amazon Bedrock"):
        assert needle in open_items, needle


LEDGER_TIME = r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d"


def test_every_open_item_cites_the_ledger_or_says_that_it_is_not_ruled_yet():
    ledger = (REPO / "docs/mvp/exec-state/ledger/progress.md").read_text(encoding="utf-8")
    decided = {m[1] for m in re.finditer(rf"^- ({LEDGER_TIME}) (?:Ruling|Owner)\b", ledger, re.M)}
    for line in _items(_prr()):
        if line.startswith("- [ ]"):
            cited = re.findall(rf"progress\.md ({LEDGER_TIME})", line)
            assert bool(cited) != ("not in the ledger yet" in line), f"no reference, or two answers: {line}"
            assert set(cited) <= decided, f"the ledger has no such decision: {line}"


def test_the_record_of_a_gate_run_has_a_column_for_skipped_tests():
    section = _prr().split("## Gate runs", 1)[1]
    assert section.count("(tests, failures, errors, skipped)") == 2


def test_checklist_keeps_on_call_blocking_and_sign_off_after_the_launch():
    items = _items(_prr())
    (on_call,) = [line for line in items if "X-05" in line]
    assert on_call.startswith("- [ ]") and "blocks go-live" in on_call
    sign_off = [line for line in items if "X-04" in line or "X-15" in line]
    assert sign_off and all(line.startswith("- [ ]") and "2026-12-23" in line for line in sign_off
                            if "clinician" in line.lower() and "sign" in line.lower())


def test_every_ticked_item_names_evidence_that_exists():
    ticked = [line for line in _items(_prr()) if line.lower().startswith("- [x]")]
    for line in ticked:
        paths = re.findall(r"`((?:docs|tests|scripts)/[^`]+?)`", line)
        assert paths, f"a ticked item names no file: {line}"
        assert all((REPO / p).is_file() for p in paths), line


def test_no_gate_run_is_recorded_before_one_happened():
    section = _prr().split("## Gate runs", 1)[1]
    assert not [line for line in _items(section) if line.lower().startswith("- [x]")]


# --------------------------------------------------------------------------- plan


def _repo_test_dirs() -> set[str]:
    found = set()
    for path in REPO.rglob("test_*.py"):
        parts = path.relative_to(REPO).parts
        if not any(p.startswith(".") for p in parts) and parts[0] != "docs":
            found.add(path.relative_to(REPO).as_posix())
    return found


def test_release_gate_runs_every_suite_twice_in_the_strict_production_profile():
    steps = release_gate.plan(environment="production", runs=2)
    first, second = [s.suite for s in steps if s.run == 1], [s.suite for s in steps if s.run == 2]
    assert first == second and len(first) == len(set(first))
    realinfra = {p.name for p in (REPO / "tests" / "realinfra").iterdir() if p.is_dir() and any(p.glob("test_*.py"))}
    assert set(first) == ({s.path for s in SUITES} | {f"tests/realinfra/{n}" for n in realinfra}
                          | {"tests/migrations", "tests/build", "tests/e2e"})
    assert first[-1] == "tests/e2e"
    e2e = next(s for s in steps if s.suite == "tests/e2e")
    assert {"SOLACE_E2E_PROFILE": "strict", "SOLACE_E2E_ENVIRONMENT": "production", "SOLACE_BARRIER_WAVE": "5",
            "SOLACE_REQUIRE_REALINFRA": "1"}.items() <= e2e.env.items()
    # a skipped real-infrastructure test is a failure in every suite, and nothing is selected away
    assert all(s.env["SOLACE_REQUIRE_REALINFRA"] == "1" and s.env["ENVIRONMENT"] == "test" for s in steps)
    assert not any(a in ("-m", "-k") or a.startswith(("--deselect", "--ignore")) for s in steps for a in s.argv[3:])
    # an xfail marker, strict or not, excuses nothing: the test counts as if it had none
    assert all("--runxfail" in s.argv for s in steps)
    reports = [a for s in steps for a in s.argv if a.startswith("--junitxml=")]
    assert len(reports) == len(steps) == len(set(reports))


def test_every_test_file_of_the_repository_is_in_the_plan():
    suites = [s.suite for s in release_gate.plan(environment="staging", runs=1)]
    missed = [f for f in _repo_test_dirs() if not any(f == s or f.startswith(s + "/") for s in suites)]
    assert missed == []


# --------------------------------------------------------------------------- the command for the host


def test_release_gate_archives_one_commit_with_its_stored_line_ends(tmp_path):   # DEPLOY.md section 5
    assert release_gate.archive_command(REV, out=tmp_path) == [
        "git", "-C", str(REPO), "-c", "core.autocrlf=false", "-c", "core.eol=lf", "archive", "--format=zip",
        "-o", str(tmp_path / f"{REV}.zip"), REV]


def _request(**changes):
    args = {"sha256": SHA, "attempt": ATTEMPT, "environment": "production", "timeout_hours": 8, **changes}
    return release_gate.send_command_request(REV, INSTANCE, BUCKET, **args)


def test_release_gate_runs_on_the_staging_host_from_a_commit_archive():   # D-25
    req = _request()
    assert req["DocumentName"] == "AWS-RunShellScript" and req["InstanceIds"] == [INSTANCE]
    assert req["Parameters"]["executionTimeout"] == ["28800"]
    assert (req["OutputS3BucketName"], req["OutputS3KeyPrefix"]) == (BUCKET, f"gate/{REV}/ssm-output/")
    cmds = "\n".join(req["Parameters"]["commands"])
    assert "scripts/ci/build_images.py --all --tag gate-0123456" in cmds and "--probe" in cmds
    assert "scripts/test/release_gate.py run --environment production --runs 2" in cmds
    assert f"--upload-to s3://{BUCKET}/gate/{REV}/results/{ATTEMPT}/" in cmds and f"--rev {REV}" in cmds
    assert f"--archive /tmp/{REV}.zip" in cmds   # the host has no git data: it compares its folder with the archive
    assert "/usr/local/bin/uv venv .venv --python python3.12" in cmds
    assert "/usr/local/bin/uv pip sync --python .venv/bin/python --require-hashes requirements-dev.lock" in cmds
    assert "git " not in cmds and not re.search(r"(?i)aws_secret_access_key|aws_access_key_id|SOPS_AGE_KEY", cmds)
    assert "get-secret-value" not in cmds


def test_the_host_stops_at_the_first_failure_and_checks_before_it_unpacks():
    lines = release_gate.host_commands(REV, BUCKET, sha256=SHA, attempt=ATTEMPT)
    assert lines[0] == "set -eu"

    def at(text):
        return next(i for i, line in enumerate(lines) if text in line)

    assert at("/opt/solace-staging-ready") < at("aws s3 cp") < at("sha256sum -c") < at("unzip -q") < at("uv venv")
    assert f"{SHA}  /tmp/{REV}.zip" in lines[at("sha256sum -c")]
    assert f"s3://{BUCKET}/artifacts/{REV}.zip" in lines[at("aws s3 cp")]
    assert "|| true" not in "\n".join(lines)


def test_the_gate_tests_the_images_that_it_builds_and_moves_no_other_tag():
    """Without the variable the end-to-end suites build and run solace/*:dev, which is also the tag of the stack of the host."""
    lines = release_gate.host_commands(REV, BUCKET, sha256=SHA, attempt=ATTEMPT)
    tag, = (line for line in lines if "SOLACE_IMAGE_TAG" in line)
    build, = (line for line in lines if "build_images.py" in line)
    assert tag == "export SOLACE_IMAGE_TAG=gate-0123456" and "--tag gate-0123456 " in build
    assert lines.index(tag) < lines.index(build) < len(lines) - 1


@pytest.mark.parametrize("docker,code,said", [
    ("echo 0123456789ab", 3, "STOP: the stack runs"), (":", 0, ""), ("exit 1", 1, "")], ids=["runs", "nothing-runs", "nobody-knows"])
def test_the_gate_does_not_start_beside_the_stack(tmp_path, docker, code, said):
    """Two strict stacks do not fit into the memory of the host, and the one with the users would lose."""
    lines = release_gate.host_commands(REV, BUCKET, sha256=SHA, attempt=ATTEMPT)
    first = next(i for i, line in enumerate(lines) if "aws s3 cp" in line)
    stop, = (line for line in lines if line.startswith("stop() "))
    check = [line for line in lines[:first] if "STACK" in line]
    assert check and "--filter label=com.docker.compose.project=solace" in check[0]
    fake = tmp_path / "docker"
    fake.write_text(f"#!/bin/sh\n{docker}\n", encoding="utf-8")
    fake.chmod(0o755)
    shutil.copy(fake, tmp_path / "aws")
    run = subprocess.run(["sh", "-c", "\n".join(["set -eu", stop, *check])], capture_output=True, text=True, timeout=30, check=False,
                         env={"PATH": f"{tmp_path}:{os.environ['PATH']}"})
    assert run.returncode == code and said in run.stderr


GATE_FAKES = {
    # what docker has: one line per thing of an earlier gate, until it is removed
    "docker": """#!/bin/sh
echo "docker $*" >> "$BOX/calls"
case "$*" in
  "ps -q --filter label=com.docker.compose.project=solace") cat "$BOX/live" ;;
  "ps -aq --filter name=solace-e2e-") cat "$BOX/left" ;;
  "ps -a --format "*) cat "$BOX/listed" ;;
  "volume ls --filter label="*) cat "$BOX/volumes" ;;
  "network ls --filter label="*) cat "$BOX/networks" ;;
  "ps --format {{.Names}}") cat "$BOX/running" ;;
  "images "*) cat "$BOX/images" ;;
  *"rm -f -v"*) [ ! -s "$BOX/stuck" ] || { cat "$BOX/stuck" >&2; exit 1; }; : > "$BOX/left"; : > "$BOX/listed" ;;
  "volume rm "* | "network rm "* | "rmi "*) [ ! -s "$BOX/refused" ] || { cat "$BOX/refused" >&2; exit 1; } ;;
esac
""",
    "aws": """#!/bin/sh
echo "aws $*" >> "$BOX/calls"
case "$*" in *" cp - "*) [ ! -e "$BOX/no-bucket" ] && cat >> "$BOX/reason" ;; *artifacts/*) cp "$BOX/zip" "$4" ;; *--recursive*) ls "$6" | sed 's/^/uploaded /' >> "$BOX/calls" ;; esac
""",
    "unzip": """#!/bin/sh
echo "unzip" >> "$BOX/calls"
""",
    "uv": """#!/bin/sh
[ "$1" = venv ] || exit 0
mkdir -p .venv/bin && cp "$BOX/bin/python" .venv/bin/python
""",
    "python": """#!/bin/sh
echo "python $1 TMPDIR=$TMPDIR" >> "$BOX/calls"
case "$1" in *release_gate.py) mkdir -p results && echo partial > results/run1.xml && . "$BOX/gate" ;; esac
""",
}


class _GateHost:
    """The commands of the gate as the host runs them: the real shell, flock and timeout, with recorders for the rest."""

    def __init__(self, box, *, hours=24):
        self.box = box
        for name in ("bin", "opt/solace-release/older/results", "tmp", "run", "proc", "root"):
            (box / name).mkdir(parents=True)
        for name, text in GATE_FAKES.items():
            (box / "bin" / name).write_text(text, encoding="utf-8")
            (box / "bin" / name).chmod(0o755)
        for name, text in {"opt/solace-staging-ready": "", "zip": ZIP.decode("latin-1"), "live": "", "left": "", "calls": "",
                           "gate": "echo '{}' > results/summary.json; exit 0", "listed": "", "volumes": "", "networks": "", "running": "", "images": "",
                           "stuck": "", "refused": "", "reason": "",
                           "proc/meminfo": "MemTotal: 16000000 kB\nMemAvailable: 15000000 kB\n"}.items():
            (box / name).write_text(text, encoding="latin-1")
        lines = release_gate.host_commands(REV, BUCKET, sha256=hashlib.sha256(ZIP).hexdigest(), attempt=ATTEMPT, timeout_hours=hours)
        self.script = re.sub(r"(?<![\w.}])/(opt|tmp|run|proc|root|usr/local/bin)(?=[/\s;]|$)",
                             lambda m: f"{box}/{'bin' if m[1].startswith('usr') else m[1]}", "\n".join(lines))

    def start(self):
        return subprocess.Popen(["sh", "-c", self.script], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, start_new_session=True,
                                env={"PATH": f"{self.box / 'bin'}:{os.environ['PATH']}", "BOX": str(self.box)})

    def run(self):
        started = self.start()
        out, err = started.communicate(timeout=60)
        return started.returncode, out + err

    @property
    def calls(self):
        return (self.box / "calls").read_text(encoding="utf-8")

    @property
    def reason(self):
        """What reached the bucket about a stop."""
        return (self.box / "reason").read_text(encoding="utf-8")


@pytest.fixture
def gate_host(tmp_path):
    return _GateHost(tmp_path / "host")


def test_a_gate_removes_what_it_and_an_earlier_one_made(gate_host):
    (gate_host.box / "left").write_text("0123456789ab\n", encoding="utf-8")        # an earlier gate that was cut off
    code, said = gate_host.run()
    assert code == 0, said
    calls = gate_host.calls.splitlines()
    first = calls.index("docker rm -f -v 0123456789ab")
    assert first < next(i for i, call in enumerate(calls) if "artifacts/" in call)   # its memory and its disk are free before this one begins
    # the project of the product is stopped, not gone: nothing here may reach it
    assert not [call for call in calls if re.search(r"prune|name=solace(?!-e2e-)|project=solace\S", call)]
    looked = {" ".join(call.split()[1:3]) for call in calls[first:] if call.startswith("docker") and "--filter" in call}
    assert looked >= {"ps -aq", "volume ls", "network ls"} and [call for call in calls if "gate-*" in call]
    assert not (gate_host.box / "opt/solace-release").exists() and list((gate_host.box / "tmp").iterdir()) == []
    assert "uploaded" not in gate_host.calls                                          # `run` has uploaded its own


def test_the_temporary_files_of_a_gate_are_on_the_disk(gate_host):
    """The one of Amazon Linux, /tmp, is memory, and a run keeps its backup target there."""
    assert gate_host.run()[0] == 0
    assert set(re.findall(r"TMPDIR=(\S*)", gate_host.calls)) == {f"{gate_host.box}/opt/solace-release/tmp"}


@pytest.mark.parametrize("available,code", [(12582911, 3), (12582912, 0)])
def test_a_gate_does_not_begin_without_memory_for_its_stack(gate_host, available, code):
    (gate_host.box / "proc/meminfo").write_text(f"MemTotal: 16000000 kB\nMemAvailable: {available} kB\n", encoding="utf-8")
    ended, said = gate_host.run()
    assert ended == code and ("STOP: less than 12 GB of memory is free" in said) == (code == 3) and ("artifacts/" in gate_host.calls) == (code == 0)


#: id, project, image and name, as `docker ps -a --format` gives them
OF_THE_PRODUCT = ["111111111111|solace|solace/user-service:r7|solace-user-service-1", "222222222222|solace|solace/user-service:gate-0123456|solace-x-1",
                  "333333333333|solace-drill|postgres:16-alpine|solace-drill-postgres-1", "444444444444||solace/sops-tools|unlock"]
OF_A_GATE = ["555555555555|solace-deploytest-0a1b2c3d|postgres:16-alpine|solace-deploytest-0a1b2c3d-postgres-1",
             "666666666666|solace-ws0412-0a1b2c3d|solace/pg-backup:gate-0123456|solace-ws0412-0a1b2c3d-pg-backup-1",
             "777777777777||solace/caddy:gate-0123456|ws035-caddy-0a1b2c3d", "888888888888|solace-e2e-ap|caddy:2.8-alpine|solace-e2e-ap-caddy-1"]


def test_a_gate_removes_the_stacks_of_all_its_suites_and_nothing_of_the_product(gate_host):
    """tests/deploy and tests/bootstrap start stacks of their own, with the images of the gate and `restart: unless-stopped`."""
    (gate_host.box / "listed").write_text("\n".join([*OF_THE_PRODUCT, *OF_A_GATE]) + "\n", encoding="utf-8")
    for kind in ("volumes", "networks"):
        (gate_host.box / kind).write_text("solace_data|solace\nsolace-drill_data|solace-drill\nsolace-deploytest-0a1b2c3d_data|solace-deploytest-0a1b2c3d\n",
                                          encoding="utf-8")
    code, said = gate_host.run()
    assert code == 0, said
    calls = gate_host.calls.splitlines()
    removed = {word for call in calls if " rm -f -v " in call for word in call.split()[4:]}
    assert removed == {row.split("|")[0] for row in OF_A_GATE}
    for kind in ("volume", "network"):
        assert {call for call in calls if call.startswith(f"docker {kind} rm")} == {f"docker {kind} rm solace-deploytest-0a1b2c3d_data"}
    # an image goes only when its containers are gone
    assert max(i for i, call in enumerate(calls) if " rm -f -v 5555" in call) < min(i for i, call in enumerate(calls) if call.startswith("docker images"))


def test_something_that_cannot_be_removed_does_not_end_the_next_gate(gate_host):
    """`set -eu`: one image that is still in use ended every repeat at once, without a reason."""
    (gate_host.box / "images").write_text("solace/pg-backup:gate-0123456\n", encoding="utf-8")
    for kind in ("volumes", "networks"):
        (gate_host.box / kind).write_text("solace-e2e-a_data|solace-e2e-a\n", encoding="utf-8")
    (gate_host.box / "refused").write_text("Error response from daemon: conflict: unable to remove\n", encoding="utf-8")
    code, said = gate_host.run()
    assert "docker rmi solace/pg-backup:gate-0123456" in gate_host.calls and code == 0 and "STOP" not in said, said


def test_a_container_that_cannot_be_removed_is_named(gate_host):
    (gate_host.box / "listed").write_text(f"{OF_THE_PRODUCT[0]}\n{OF_A_GATE[0]}\n", encoding="utf-8")
    (gate_host.box / "stuck").write_text("Error response from daemon: cannot kill\n", encoding="utf-8")
    code, said = gate_host.run()
    stop, = re.findall(r"^STOP: .*", said, re.M)
    assert code == 3 and "solace-deploytest-0a1b2c3d-postgres-1" in stop and "solace-user-service-1" not in stop and "artifacts/" not in gate_host.calls


def test_a_stop_for_memory_names_what_still_runs(gate_host):
    (gate_host.box / "proc/meminfo").write_text("MemAvailable: 1000 kB\n", encoding="utf-8")
    (gate_host.box / "running").write_text("".join(f"ws06f9-kafka-{n:08d}\n" for n in range(40)), encoding="utf-8")
    code, said = gate_host.run()
    stop, = re.findall(r"^STOP: .*", said, re.M)
    assert code == 3 and "ws06f9-kafka-00000000 ws06f9-kafka-00000001" in stop and re.fullmatch(r"STOP: [ -~]{1,300}", stop)


@pytest.mark.parametrize("trouble,said", [
    ("live", "the stack runs"), ("memory", "less than 12 GB"), ("time", "-TimeoutHours 48"), ("no-time", "-TimeoutHours 48"),
    ("build", "it built the images"), ("lock-file", "it installed the Python packages"), ("checksum", "it fetched the archive"),
    ("suites", "it ran the suites")])
def test_every_stop_of_the_host_leaves_its_reason_in_the_bucket(gate_host, trouble, said):
    """AWS shows the first 8,000 characters of the error output only, and a build alone writes more than that."""
    box, script = gate_host.box, gate_host.script
    if trouble == "live":
        (box / "live").write_text("0123456789ab\n", encoding="utf-8")
    elif trouble == "memory":
        (box / "proc/meminfo").write_text("MemAvailable: 1000 kB\n", encoding="utf-8")
    elif trouble == "time":
        (box / "gate").write_text("exec sleep 60", encoding="utf-8")
        gate_host.script = script.replace(f"+ {24 * 3600 - 1800}))", "+ 2))").replace("-gt 60", "-gt 0")
    elif trouble == "no-time":
        gate_host.script = script.replace(f"+ {24 * 3600 - 1800}))", "+ 0))")
    elif trouble == "build":
        gate_host.script = script.replace("scripts/ci/build_images.py --all", "-c 'x' && false #")
    elif trouble == "lock-file":
        (box / "bin/uv").write_text('#!/bin/sh\n[ "$1" = venv ]\n', encoding="utf-8")
    elif trouble == "checksum":
        (box / "zip").write_text("another file", encoding="utf-8")
    else:
        (box / "gate").write_text("exit 1", encoding="utf-8")            # `run` refuses the folder before it writes a summary
    code, shown = gate_host.run()
    assert code not in (0, None), shown
    line, = gate_host.reason.splitlines()
    assert re.fullmatch(r"STOP: [ -~]{1,300}", line) and said in line and f"{line}\n" in shown
    assert f"s3://{BUCKET}/gate/{REV}/results/{ATTEMPT}/stop.txt" in gate_host.calls


def test_a_red_gate_with_a_summary_needs_no_other_reason(gate_host):
    (gate_host.box / "gate").write_text("echo '{}' > results/summary.json; exit 1", encoding="utf-8")
    assert gate_host.run()[0] == 1 and gate_host.reason == ""


def test_a_reason_that_cannot_be_sent_changes_nothing_else(gate_host):
    (gate_host.box / "no-bucket").touch()
    (gate_host.box / "proc/meminfo").write_text("MemAvailable: 1000 kB\n", encoding="utf-8")
    code, said = gate_host.run()
    assert code == 3 and "STOP: less than 12 GB" in said


def test_a_gate_with_the_longest_time_is_not_told_to_take_more():
    last = "\n".join(release_gate.host_commands(REV, BUCKET, sha256=SHA, attempt=ATTEMPT, timeout_hours=48))
    assert "STOP: the time of the gate is over" not in last and "the time of the gate is over" in last and "TimeoutHours" not in last


def _until(true, seconds=20):
    end = time.monotonic() + seconds
    while not true():
        assert time.monotonic() < end
        time.sleep(0.05)


def test_a_second_gate_leaves_the_first_one_alone(gate_host):
    """The workstation can lose its network and the operator repeat the command: the first gate still runs then."""
    (gate_host.box / "gate").write_text('while [ ! -e "$BOX/go" ]; do sleep 0.1; done; exit 0', encoding="utf-8")
    first = gate_host.start()
    try:
        _until(lambda: "python scripts/test/release_gate.py" in gate_host.calls)
        before = gate_host.calls
        code, said = gate_host.run()
        assert code == 3 and "STOP: another release gate runs on this host" in said
        assert (gate_host.box / "opt/solace-release" / REV / "results/run1.xml").is_file()
        assert not re.search(r"rm|artifacts/", gate_host.calls.removeprefix(before))
    finally:
        (gate_host.box / "go").touch()
        first.communicate(timeout=60)
    assert first.returncode == 0


def test_a_gate_that_is_broken_off_uploads_what_it_has_and_cleans_up(gate_host):
    """`pkill` of the run, as the runbook has it."""
    (gate_host.box / "gate").write_text('echo $$ > "$BOX/pid"; exec sleep 60', encoding="utf-8")
    started = gate_host.start()
    _until(lambda: (gate_host.box / "pid").exists() and (gate_host.box / "pid").read_text())
    os.kill(int((gate_host.box / "pid").read_text()), signal.SIGTERM)
    started.communicate(timeout=60)
    assert started.returncode not in (0, None) and "uploaded run1.xml" in gate_host.calls
    assert f"s3://{BUCKET}/gate/{REV}/results/{ATTEMPT}/" in gate_host.calls
    assert not (gate_host.box / "opt/solace-release").exists() and gate_host.calls.count("docker ps -aq --filter name=solace-e2e-") == 2


def test_a_gate_ends_itself_before_aws_does(gate_host):
    """What AWS ends has no time to clean up, and leaves a whole second stack on the host."""
    lines = release_gate.host_commands(REV, BUCKET, sha256=SHA, attempt=ATTEMPT, timeout_hours=8)
    until, = re.findall(r"^UNTIL=\$\(\(\$\(date \+%s\) \+ (\d+)\)\)$", "\n".join(lines), re.M)
    assert int(until) == 8 * 3600 - 1800
    assert _request(timeout_hours=8)["Parameters"]["commands"][lines.index(f"UNTIL=$(($(date +%s) + {until}))")].endswith(f"+ {until}))")
    (gate_host.box / "gate").write_text("exec sleep 60", encoding="utf-8")
    gate_host.script = gate_host.script.replace(f"+ {24 * 3600 - 1800}))", "+ 2))").replace("-gt 60", "-gt 0")
    code, said = gate_host.run()
    assert code == 124 and "STOP: the time of the gate is over" in said and "uploaded run1.xml" in gate_host.calls
    assert not (gate_host.box / "opt/solace-release").exists()


def test_no_time_left_is_no_time_without_a_limit(gate_host):
    gate_host.script = gate_host.script.replace(f"+ {24 * 3600 - 1800}))", "+ 0))")   # `timeout 0` would never end
    code, said = gate_host.run()
    assert code == 3 and "STOP: the time of the gate is over" in said and "python scripts/test/release_gate.py" not in gate_host.calls


@pytest.mark.parametrize("change", [
    {"rev": "main"}, {"rev": REV[:7]}, {"rev": f"{REV}; id"}, {"bucket": "b;id"}, {"bucket": "other bucket"},
    {"sha256": "x"}, {"sha256": ""}, {"attempt": ""}, {"attempt": "a;id"}, {"environment": "test"}, {"environment": "production; id"}])
def test_nothing_unchecked_reaches_the_root_shell(change):
    args = {"rev": REV, "bucket": BUCKET, "sha256": SHA, "attempt": ATTEMPT, "environment": "production", **change}
    with pytest.raises(ValueError):
        release_gate.host_commands(args.pop("rev"), args.pop("bucket"), **args)


@pytest.mark.parametrize("hours", [0, 49, -1])
def test_the_execution_timeout_stays_in_the_range_of_the_document(hours):
    with pytest.raises(ValueError):
        _request(timeout_hours=hours)


# --------------------------------------------------------------------------- preflight


def _clients():
    cfg = Config(signature_version=UNSIGNED)
    return release_gate.GateClients(**{n: boto3.client(s, region_name="us-east-1", config=cfg) for n, s in
                                       (("sts", "sts"), ("cfn", "cloudformation"), ("ssm", "ssm"), ("iam", "iam"),
                                        ("s3", "s3"))})


class _Stubs:
    """Every client is stubbed: an unexpected call raises UnStubbedResponseError instead of reaching AWS."""

    def __init__(self) -> None:
        self.clients = _clients()
        self.sts, self.cfn, self.ssm, self.iam, self.s3 = (
            Stubber(c) for c in (self.clients.sts, self.clients.cfn, self.clients.ssm, self.clients.iam, self.clients.s3))

    def __enter__(self):
        for stub in (self.sts, self.cfn, self.ssm, self.iam, self.s3):
            stub.activate()
        return self

    def __exit__(self, kind, *exc):
        for stub in (self.sts, self.cfn, self.ssm, self.iam, self.s3):
            stub.deactivate()
            if kind is None:
                stub.assert_no_pending_responses()

    def identity(self, arn=ARN, account="253025918446"):
        self.sts.add_response("get_caller_identity", {"UserId": "AIDEXAMPLE", "Account": account, "Arn": arn})

    def stack(self, outputs=None):
        outputs = {"InstanceId": INSTANCE, "ArtifactBucketName": BUCKET} if outputs is None else outputs
        self.cfn.add_response("describe_stacks", {"Stacks": [{
            "StackName": "solace-staging", "CreationTime": datetime(2026, 1, 1, tzinfo=timezone.utc),
            "StackStatus": "CREATE_COMPLETE",
            "Outputs": [{"OutputKey": k, "OutputValue": v} for k, v in outputs.items()]}]},
            {"StackName": "solace-staging"})

    def host(self, ping="Online"):
        found = [] if ping is None else [{"InstanceId": INSTANCE, "PingStatus": ping}]
        self.ssm.add_response("describe_instance_information", {"InstanceInformationList": found},
                              {"Filters": [{"Key": "InstanceIds", "Values": [INSTANCE]}]})

    def simulate(self, decisions=("allowed",) * 6):
        for decision in decisions:
            self.iam.add_response("simulate_principal_policy", {"EvaluationResults": [
                {"EvalActionName": "x:y", "EvalDecision": decision}]})

    def ready(self):
        self.identity()
        self.stack()
        self.host()
        self.simulate()


def test_release_gate_preflight_stops_without_the_deployer_policy(capsys):   # D-25: a stop, never a local fallback
    with _Stubs() as stubs:
        stubs.identity()
        stubs.cfn.add_client_error("describe_stacks", service_error_code="AccessDenied", http_status_code=403,
                                   expected_params={"StackName": "solace-staging"})
        assert release_gate.preflight(stubs.clients) == 3   # nothing after the stop: no SendCommand, no upload
    out = capsys.readouterr().out
    assert "STOP D-25: describe_stacks AccessDenied" in out
    for name in ("SolaceStagingDeployerForMedCodexLocal", "SolaceStagingRolesForMedCodexLocal",
                 "SolaceStagingHostForMedCodexLocal", "solace-staging-boundary"):
        assert name in out


def test_preflight_passes_when_the_host_is_online_and_every_action_is_allowed(capsys):
    seen = []
    with _Stubs() as stubs:
        stubs.ready()
        stubs.clients.iam.meta.events.register("provide-client-params.iam.SimulatePrincipalPolicy",
                                               lambda params, **_: seen.append(params))
        assert release_gate.preflight(stubs.clients) == 0
    assert "STOP" not in capsys.readouterr().out
    assert {p["PolicySourceArn"] for p in seen} == {ARN}
    asked = {(a, p["ResourceArns"][0]) for p in seen for a in p["ActionNames"]}
    instance = f"arn:aws:ec2:us-east-1:253025918446:instance/{INSTANCE}"
    assert {("ssm:SendCommand", instance),
            ("ssm:SendCommand", "arn:aws:ssm:us-east-1::document/AWS-RunShellScript"),
            ("s3:PutObject", f"arn:aws:s3:::{BUCKET}/artifacts/*"),
            ("s3:GetObject", f"arn:aws:s3:::{BUCKET}/artifacts/*")} <= asked
    # the deployer policy scopes the host by its tag: a simulation without it reports a denial that is not real
    (on_instance,) = [p for p in seen if p["ResourceArns"] == [instance]]
    assert {"ContextKeyName": "ssm:resourceTag/Project", "ContextKeyValues": ["solace-staging"],
            "ContextKeyType": "string"} in on_instance["ContextEntries"]
    # and its objects by the account of the bucket
    on_objects = [p for p in seen if p["ResourceArns"][0].startswith(f"arn:aws:s3:::{BUCKET}/")]
    assert {a for p in on_objects for a in p["ActionNames"]} == {"s3:PutObject", "s3:GetObject"}
    assert all({"ContextKeyName": "aws:ResourceAccount", "ContextKeyValues": ["253025918446"],
                "ContextKeyType": "string"} in p["ContextEntries"] for p in on_objects)


@pytest.mark.parametrize("fault, expected", [
    ("account", "get_caller_identity"), ("output", "describe_stacks"), ("offline", "ConnectionLost"),
    ("absent", "describe_instance_information"), ("denied", "implicitDeny"), ("empty", "simulate_principal_policy"),
    ("iam_error", "AccessDenied")])
def test_preflight_fails_closed(capsys, fault, expected):
    with _Stubs() as stubs:
        stubs.identity(account="111111111111" if fault == "account" else "253025918446")
        if fault != "account":
            stubs.stack({"InstanceId": INSTANCE} if fault == "output" else None)
        if fault not in ("account", "output"):
            stubs.host({"offline": "ConnectionLost", "absent": None}.get(fault, "Online"))
        if fault == "denied":
            stubs.simulate(("allowed", "implicitDeny"))
        elif fault == "empty":
            stubs.iam.add_response("simulate_principal_policy", {"EvaluationResults": []})
        elif fault == "iam_error":
            stubs.iam.add_client_error("simulate_principal_policy", service_error_code="AccessDenied")
        assert release_gate.preflight(stubs.clients) == 3
    out = capsys.readouterr().out
    assert "STOP D-25" in out and expected in out


def test_a_missing_profile_is_a_stop_and_prints_no_message(monkeypatch, capsys):
    monkeypatch.setenv("AWS_CONFIG_FILE", os.devnull)
    monkeypatch.setenv("AWS_SHARED_CREDENTIALS_FILE", os.devnull)
    assert release_gate.main(["preflight", "--profile", "no-such-profile"]) == 3
    assert capsys.readouterr().out.startswith("STOP D-25: profile ProfileNotFound")


def test_the_clients_come_from_the_profile_and_no_static_key(monkeypatch):
    made = []

    class _Session:
        def __init__(self, **kwargs):
            made.append(kwargs)

        def client(self, name):
            return name

    monkeypatch.setattr(boto3, "Session", _Session)
    clients = release_gate.GateClients.from_profile("medcodex-local", "us-east-1")
    assert made == [{"profile_name": "medcodex-local", "region_name": "us-east-1"}]
    assert (clients.sts, clients.cfn, clients.ssm, clients.iam, clients.s3) == ("sts", "cloudformation", "ssm", "iam", "s3")
    assert (release_gate.GATE_STACK, release_gate.GATE_REGION, release_gate.GATE_PROFILE) == (
        "solace-staging", "us-east-1", "medcodex-local")


# --------------------------------------------------------------------------- remote


ZIP = b"synthetic archive"


def _summary(**changes):
    run = {"tests": 10, "failures": 0, "errors": 0, "skipped": 0, "unexcused": 0}
    return {"rev": REV, "environment": "production", "label": "GATE", "ok": True, "failed": [],
            "runs": [{"run": 1, **run}, {"run": 2, **run}], **changes}


def _runs(first, second):
    whole = {"tests": 10, "failures": 0, "errors": 0, "skipped": 0, "unexcused": 0}
    return _summary(runs=[{"run": 1, **whole, **first}, {"run": 2, **whole, **second}])


@pytest.fixture
def git(monkeypatch):
    calls = []
    monkeypatch.setattr(release_gate, "_new_attempt", lambda: ATTEMPT)

    def fake(argv, **kwargs):
        calls.append(list(argv))
        if "cat-file" in argv:
            return subprocess.CompletedProcess(argv, 0, stdout="commit\n")
        assert "archive" in argv
        Path(argv[argv.index("-o") + 1]).write_bytes(ZIP)
        return subprocess.CompletedProcess(argv, 0)

    monkeypatch.setattr(release_gate.subprocess, "run", fake)
    return calls


def _remote(stubs, out, *, statuses=("InProgress", "Success"), summary=None, keys=("summary.json",)):
    stubs.ready()
    stubs.s3.add_response("put_object", {}, {"Bucket": BUCKET, "Key": f"artifacts/{REV}.zip", "Body": ANY})
    stubs.ssm.add_response("send_command", {"Command": {"CommandId": COMMAND_ID}})
    stubs.ssm.add_client_error("get_command_invocation", service_error_code="InvocationDoesNotExist")
    for status in statuses:
        stubs.ssm.add_response("get_command_invocation", {"CommandId": COMMAND_ID, "Status": status},
                               {"CommandId": COMMAND_ID, "InstanceId": INSTANCE})
    prefix = f"gate/{REV}/results/{ATTEMPT}/"
    stubs.s3.add_response("list_objects_v2", {"Contents": [{"Key": prefix + k} for k in keys], "IsTruncated": False},
                          {"Bucket": BUCKET, "Prefix": prefix})
    body = json.dumps(_summary() if summary is None else summary).encode()
    for key in keys:
        if ".." not in key:
            stubs.s3.add_response("get_object", {"Body": StreamingBody(io.BytesIO(body), len(body))},
                                  {"Bucket": BUCKET, "Key": prefix + key})
    waits = []
    code = release_gate.remote(stubs.clients, rev=REV, out=out, sleep=waits.append)
    return code, waits


def test_remote_ships_the_commit_with_its_checksum_and_passes_on_two_green_runs(tmp_path, git):
    sent = {}
    with _Stubs() as stubs:
        stubs.clients.ssm.meta.events.register("provide-client-params.ssm.SendCommand",
                                               lambda params, **_: sent.update(params))
        code, waits = _remote(stubs, tmp_path, keys=("summary.json", "run1/tests__e2e.xml"))
    assert code == 0 and waits and set(waits) == {60}
    assert hashlib.sha256(ZIP).hexdigest() in "\n".join(sent["Parameters"]["commands"])
    assert (tmp_path / REV / COMMAND_ID / "run1" / "tests__e2e.xml").is_file()


@pytest.mark.parametrize("summary", [
    _summary(ok=False),
    _summary(rev="f" * 40),
    _summary(environment="staging"),
    _summary(label="REHEARSAL"),
    _summary(runs=_summary()["runs"][:1]),
    _runs({}, {"tests": 9}),
    _runs({"tests": 0}, {"tests": 0}),
    _runs({"failures": 1}, {}),
    _runs({"errors": 1}, {}),
    _runs({"skipped": 1, "unexcused": 1}, {"skipped": 1, "unexcused": 1}),
    _runs({}, {"skipped": 1}),
    _runs({"skipped": 10}, {"skipped": 10}),
    _summary(runs=[{"run": n, "tests": 10, "failures": 0, "errors": 0, "skipped": 0} for n in (1, 2)]),
], ids=["not-ok", "other-rev", "other-environment", "rehearsal", "one-run", "count-drop", "no-tests", "failure", "error",
        "unexcused-skip", "skip-in-one-run", "all-skipped", "skips-not-judged"])
def test_remote_refuses_a_summary_that_is_not_two_green_runs(tmp_path, git, summary):
    with _Stubs() as stubs:
        assert _remote(stubs, tmp_path, summary=summary)[0] == 1


@pytest.mark.parametrize("status", ["Failed", "Cancelled", "TimedOut"])
def test_remote_fails_when_the_command_fails_even_with_a_green_summary(tmp_path, git, status, capsys):
    with _Stubs() as stubs:
        assert _remote(stubs, tmp_path, statuses=(status,))[0] == 1
    assert status in capsys.readouterr().out


@pytest.mark.parametrize("status,cut", [("Failed", False), ("Success", False), ("TimedOut", True), ("Cancelled", True)])
def test_a_gate_that_was_cut_off_says_what_can_be_left_on_the_host(tmp_path, git, status, cut, capsys):
    with _Stubs() as stubs:
        _remote(stubs, tmp_path, statuses=(status,))
    said = capsys.readouterr().out
    assert ('"When a gate was cut off"' in said) == cut and all((line in said) == cut for line in release_gate.CLEAN_UP) and COMMAND_ID in said


def test_the_reason_of_a_stop_on_the_host_reaches_the_operator(tmp_path, git, capsys):
    """`status Failed` alone sends somebody to look for a red test when only the stack was still running."""
    with _Stubs() as stubs:
        stubs.ready()
        stubs.s3.add_response("put_object", {})
        stubs.ssm.add_response("send_command", {"Command": {"CommandId": COMMAND_ID}})
        stubs.ssm.add_response("get_command_invocation", {"Status": "Failed", "StandardErrorContent":
                                                          "+ x\nSTOP: the stack runs on this host. Stop it\nassert 'STOP: a value of a test'\n"})
        stubs.s3.add_response("list_objects_v2", {"IsTruncated": False})
        assert release_gate.remote(stubs.clients, rev=REV, out=tmp_path, sleep=lambda _: None) == 1
    said = capsys.readouterr().out
    assert "the host says: STOP: the stack runs on this host. Stop it\n" in said and "a value of a test" not in said


@pytest.mark.parametrize("answer,stop,said", [
    ({}, b"STOP: the time of the gate is over. Repeat it with -TimeoutHours 48\n", "-TimeoutHours 48"),
    ({"ResponseCode": 124}, None, "-TimeoutHours 48"),                          # the host could not send it
    ({}, b"STOP: a \x1b[31mred\nnothing of ours\n", None)], ids=["from-the-bucket", "from-the-exit-code", "not-ours"])
def test_the_reason_arrives_behind_more_output_than_aws_shows(tmp_path, git, capsys, answer, stop, said):
    noise = "".join(f"#{n} building with a line that is long enough\n" for n in range(2000))
    late = "STOP: the time of the gate is over. Repeat it with -TimeoutHours 48\n"
    key = f"gate/{REV}/results/{ATTEMPT}/stop.txt"
    with _Stubs() as stubs:
        stubs.ready()
        stubs.clients.s3 = _Bucket({key: stop} if stop else {})
        stubs.ssm.add_response("send_command", {"Command": {"CommandId": COMMAND_ID}})
        stubs.ssm.add_response("get_command_invocation", {"Status": "Failed", "StandardErrorContent": (noise + late)[:8000], **answer})
        assert release_gate.remote(stubs.clients, rev=REV, out=tmp_path, sleep=lambda _: None) == 1
    out = capsys.readouterr().out
    assert out.count("the host says: ") == (1 if said else 0) and (said or "GATE FAILED") in out and "nothing of ours" not in out


def test_a_reason_that_arrives_twice_is_shown_once(tmp_path, git, capsys):
    line = "STOP: the stack runs on this host. Stop it"
    with _Stubs() as stubs:
        stubs.ready()
        stubs.clients.s3 = _Bucket({f"gate/{REV}/results/{ATTEMPT}/stop.txt": f"{line}\n".encode()})
        stubs.ssm.add_response("send_command", {"Command": {"CommandId": COMMAND_ID}})
        stubs.ssm.add_response("get_command_invocation", {"Status": "Failed", "StandardErrorContent": f"{line}\n"})
        release_gate.remote(stubs.clients, rev=REV, out=tmp_path, sleep=lambda _: None)
    assert capsys.readouterr().out.count(line) == 1


def test_the_runbook_has_the_clean_up_of_the_gate():
    text = (REPO / "docs/runbooks/deploy.md").read_text(encoding="utf-8")
    part = text.split("\n### When a gate was cut off\n", 1)[1].split("\n## ", 1)[0]
    blocks = re.findall(r"^```bash\n(.*?)^```$", part, re.M | re.S)
    assert "\n".join(release_gate.CLEAN_UP) + "\n" in blocks
    (end,) = (b for b in blocks if "solace-release-gate.lock" in b and "pkill" in b)
    pattern = re.search(r"pkill -f '([^']+)'", end)[1]
    commands = release_gate.host_commands(REV, BUCKET, sha256=SHA, attempt=ATTEMPT)
    assert len([line for line in commands if re.search(pattern, line)]) == 2                # the build and the run: whatever takes long
    gate = " ".join(text.split("\n## Release gate (D-25)\n", 1)[1].split("\n### ", 1)[0].split())
    assert "never beside a stack with users" in gate and "12 GB" in gate and "Stop the services in order" in gate


def test_remote_prints_the_skipped_tests_too(tmp_path, git, capsys):
    with _Stubs() as stubs:
        assert _remote(stubs, tmp_path, summary=_runs({"skipped": 4}, {"skipped": 4}))[0] == 0
    out = capsys.readouterr().out
    assert "(tests, failures, errors, skipped)" in out and "[(10, 0, 0, 4), (10, 0, 0, 4)]" in out


class _Bucket:
    """An S3 client over a dictionary: the results of an earlier command for the same commit are still in it."""

    def __init__(self, objects):
        self.objects = objects

    def put_object(self, *, Bucket, Key, Body):
        self.objects[Key] = Body.read()

    def get_paginator(self, name):
        assert name == "list_objects_v2"
        return self

    def paginate(self, *, Bucket, Prefix):
        return [{"Contents": [{"Key": key} for key in self.objects if key.startswith(Prefix)]}]

    def get_object(self, *, Bucket, Key):
        return {"Body": io.BytesIO(self.objects[Key])}


@pytest.mark.parametrize("older", ["", "b" * 32 + "/"], ids=["of-the-commit", "of-another-command"])
def test_a_failed_command_never_shows_the_results_of_an_earlier_one(tmp_path, git, monkeypatch, capsys, older):
    green = json.dumps(_summary()).encode()
    with _Stubs() as stubs:
        stubs.ready()
        stubs.clients.s3 = _Bucket({f"gate/{REV}/results/{older}summary.json": green})
        stubs.ssm.add_response("send_command", {"Command": {"CommandId": COMMAND_ID}})
        stubs.ssm.add_response("get_command_invocation", {"CommandId": COMMAND_ID, "Status": "Failed"})
        assert release_gate.remote(stubs.clients, rev=REV, out=tmp_path, sleep=lambda _: None) == 1
    assert not list(tmp_path.rglob("summary.json")) and "(10, 0, 0" not in capsys.readouterr().out


def test_every_command_gets_its_own_folder_for_the_results(tmp_path, git, monkeypatch):
    monkeypatch.undo()
    first, second = release_gate._new_attempt(), release_gate._new_attempt()
    assert first != second and all(re.fullmatch(r"[0-9a-f]{32}", a) for a in (first, second))


def test_remote_fails_without_a_summary_and_writes_no_key_outside_its_folder(tmp_path, git):
    with _Stubs() as stubs:
        assert _remote(stubs, tmp_path / "out", keys=("../../escape.json",))[0] == 1
    assert not (tmp_path / "escape.json").exists() and not list(tmp_path.rglob("escape.json"))


def test_remote_stops_at_the_preflight_before_it_archives_or_uploads(tmp_path, git):
    with _Stubs() as stubs:
        stubs.identity()
        stubs.cfn.add_client_error("describe_stacks", service_error_code="AccessDenied")
        assert release_gate.remote(stubs.clients, rev=REV, out=tmp_path) == 3
    assert git == []


def test_remote_takes_a_commit_and_nothing_else(tmp_path, monkeypatch):
    monkeypatch.setattr(release_gate.subprocess, "run",
                        lambda argv, **_: subprocess.CompletedProcess(argv, 0, stdout="tree\n"))
    with _Stubs() as stubs:
        stubs.ready()
        assert release_gate.remote(stubs.clients, rev=REV, out=tmp_path) == 1


def test_remote_reports_a_refused_upload_without_its_message(tmp_path, git, capsys):
    with _Stubs() as stubs:
        stubs.ready()
        stubs.s3.add_client_error("put_object", service_error_code="AccessDenied", service_message="secret detail")
        assert release_gate.remote(stubs.clients, rev=REV, out=tmp_path) == 1
    out = capsys.readouterr().out
    assert "AccessDenied" in out and "secret detail" not in out


# --------------------------------------------------------------------------- run


class _Pytest:
    """Stands for pytest and the aws CLI: writes the JUnit file a step asks for."""

    def __init__(self, result=None, upload=0):
        self.result = result or (lambda suite, run: (3, 0, 0, 0))
        self.upload = upload
        self.calls: list[tuple[list[str], dict]] = []

    def __call__(self, argv, **kwargs):
        self.calls.append((list(argv), kwargs.get("env") or {}))
        if argv[0] == "git":
            return subprocess.CompletedProcess(argv, 0, stdout=self.git(argv[argv.index("-C") + 2:]))
        if argv[0] == "aws":
            return subprocess.CompletedProcess(argv, self.upload)
        if "-c" in argv:
            return subprocess.CompletedProcess(argv, 0)
        report = Path(next(a for a in argv if a.startswith("--junitxml=")).split("=", 1)[1])
        made = self.result(argv[3], int(report.parent.name[3:]))
        if made is None:
            return subprocess.CompletedProcess(argv, 0)
        tests, failures, errors, rc, *cases = made
        skipped = sum("<skipped" in case for case in cases)
        report.parent.mkdir(parents=True, exist_ok=True)
        report.write_text(f'<testsuites><testsuite tests="{tests}" failures="{failures}" errors="{errors}" '
                          f'skipped="{skipped}">{"".join(cases)}</testsuite></testsuites>', encoding="utf-8")
        return subprocess.CompletedProcess(argv, rc)

    head, changes = REV, ""

    def git(self, arguments):
        if "status" in arguments:
            return self.changes
        if "ls-tree" in arguments:   # the commit has every file of the folder
            return "\0".join(release_gate._files(release_gate.ROOT))
        return {"HEAD": self.head, "HEAD^{tree}": TREE}.get(arguments[-1], "") + "\n"


def _run(monkeypatch, out, fake, **kwargs):
    monkeypatch.setattr(release_gate.subprocess, "run", fake)
    code = release_gate.run(environment="production", runs=2, out=out, rev=REV, **kwargs)
    return code, json.loads((out / "summary.json").read_text(encoding="utf-8"))


def test_run_passes_on_two_equal_green_runs(tmp_path, monkeypatch):
    fake = _Pytest()
    code, summary = _run(monkeypatch, tmp_path, fake)
    suites = len(release_gate.plan(environment="production", runs=1))
    assert code == 0 and summary["ok"] is True and summary["failed"] == []
    assert (summary["rev"], summary["environment"], summary["label"]) == (REV, "production", "GATE")
    assert [(r["run"], r["tests"], r["failures"], r["errors"]) for r in summary["runs"]] == [
        (1, 3 * suites, 0, 0), (2, 3 * suites, 0, 0)]
    assert sum("pytest" in argv for argv, _ in fake.calls) == 2 * suites


def _second_run_of(suite, made):
    return lambda name, run: made if (name, run) == (suite, 2) else (3, 0, 0, 0)


@pytest.mark.parametrize("made", [(3, 1, 0, 1), (3, 0, 1, 1), (3, 0, 0, 2), (2, 0, 0, 0), (4, 0, 0, 0), (0, 0, 0, 0), None],
                         ids=["failure", "error", "exit-code", "count-drop", "count-rise", "no-tests", "no-report"])
def test_run_fails_on_any_failure_or_count_change(tmp_path, monkeypatch, made):
    fake = _Pytest(_second_run_of("tests/clinical", made))
    code, summary = _run(monkeypatch, tmp_path, fake)
    assert code == 1 and summary["ok"] is False
    assert [f["suite"] for f in summary["failed"]] == ["tests/clinical"]
    # a red suite stops nothing: every suite of both runs still ran
    assert sum("pytest" in argv for argv, _ in fake.calls) == 2 * len(release_gate.plan(environment="production", runs=1))


def _case(module, name, kind="pytest.skip", reason="no reason"):
    return f"""<testcase classname="{module}" name="{name}"><skipped type="{kind}" message="{reason}"/></testcase>"""


IAC_STAGE = "tests.build.test_mvp_043_iac_lint_stage"
NO_GUARD = "cfn-guard not installed; the iac job of CI runs it"
STEP_ITSELF = "test_the_planted_fault_step_passes_only_when_no_case_skips[True]"
EXCUSED = _case("tests.scripts.test_append_commit_cmds", "test_a",
                reason="needs PowerShell to parse the generated script")


@pytest.mark.parametrize("case", [
    _case("tests.scripts.test_x", "test_a", reason="gpg is not installed"),
    _case("tests.scripts.test_x", "test_a", kind="pytest.xfail", reason="flaky"),
    _case("", "tests.scripts.test_x", reason="a whole module"),
    _case("tests.scripts.test_append_commit_cmds", "test_a", reason="another reason"),
    _case("tests.scripts.test_append_commit_cmds_2", "test_a", reason="needs PowerShell to parse the generated script"),
    _case("tests.scripts.test_append_commit_cmds", "test_a", kind="pytest.xfail",
          reason="needs PowerShell to parse the generated script"),
    _case(IAC_STAGE, "test_a_rule_that_the_ci_job_does_not_select", reason=NO_GUARD),
    _case(IAC_STAGE, STEP_ITSELF.replace("True", "False"), reason=NO_GUARD),
    "<!-- <skipped -->",
], ids=["skip", "xfail", "module", "other-reason", "other-module", "excused-as-xfail", "no-other-job-runs-it",
        "beside-a-single-case", "counted-but-not-listed"])
def test_a_skip_that_nobody_excused_fails_the_gate(tmp_path, monkeypatch, case):
    fake = _Pytest(lambda suite, run: (3, 0, 0, 0, case) if suite == "tests/scripts" else (3, 0, 0, 0))
    code, summary = _run(monkeypatch, tmp_path, fake)
    assert code == 1 and summary["ok"] is False
    assert [(f["run"], f["suite"]) for f in summary["failed"]] == [(1, "tests/scripts"), (2, "tests/scripts")]
    assert [(r["skipped"], r["unexcused"]) for r in summary["runs"]] == [(1, 1), (1, 1)]


@pytest.mark.parametrize("case", [
    EXCUSED, _case(IAC_STAGE, "test_the_real_cfn_guard_run_refuses_these_faults_too[a]", reason=NO_GUARD),
    _case(IAC_STAGE, STEP_ITSELF, reason=NO_GUARD)], ids=["any-case", "part-of-the-name", "a-single-case"])
def test_an_excused_skip_is_counted_and_passes(tmp_path, monkeypatch, case):
    fake = _Pytest(lambda suite, run: (3, 0, 0, 0, case) if suite == "tests/scripts" else (3, 0, 0, 0))
    code, summary = _run(monkeypatch, tmp_path, fake)
    assert code == 0 and [(r["skipped"], r["unexcused"]) for r in summary["runs"]] == [(1, 0), (1, 0)]


@pytest.mark.parametrize("made", [
    lambda run: (3, 0, 0, 0, EXCUSED) if run == 2 else (3, 0, 0, 0),
    lambda run: (3, 0, 0, 0, EXCUSED.replace("test_a", f"test_{run}")),
    lambda run: (1, 0, 0, 0, EXCUSED),
], ids=["only-in-run-2", "another-test-in-run-2", "whole-suite"])
def test_an_excused_skip_fails_when_the_runs_differ_or_nothing_else_ran(tmp_path, monkeypatch, made):
    fake = _Pytest(lambda suite, run: made(run) if suite == "tests/scripts" else (3, 0, 0, 0))
    code, summary = _run(monkeypatch, tmp_path, fake)
    assert code == 1 and {f["suite"] for f in summary["failed"]} == {"tests/scripts"}


def test_every_excuse_is_reviewed_and_still_needed():
    assert 0 < len(release_gate.EXCUSED_SKIPS) <= 6
    for excuse in release_gate.EXCUSED_SKIPS:
        source = (REPO / f"{excuse.module.replace('.', '/')}.py").read_text(encoding="utf-8")
        library = re.fullmatch(r"could not import '(\w+)': No module named '\1'", excuse.reason)
        assert (f'importorskip("{library[1]}")' if library else excuse.reason) in source, excuse.module
        assert len(excuse.why) > 20
        if library:   # an excuse for a library that a lock installs would hide a broken install
            assert library[1].lower() not in (REPO / "requirements-dev.lock").read_text(encoding="utf-8").lower()


def test_a_skip_for_lack_of_cfn_guard_is_excused_only_where_the_ci_job_runs_the_case():
    steps = yaml.safe_load((REPO / ".github/workflows/ci.yml").read_text(encoding="utf-8"))["jobs"]["iac"]["steps"]
    (command,) = [line for s in steps for line in s.get("run", "").splitlines() if " -m pytest " in line]
    selected = re.search(r" -k (\w+) ", command)[1]
    excuses = [e for e in release_gate.EXCUSED_SKIPS if "cfn-guard" in e.reason]
    assert {f"{e.module.replace('.', '/')}.py" for e in excuses} == set(re.findall(r"tests/\S+\.py", command))
    # one case starts that step itself: the step cannot select it without starting itself again and again
    (single,) = [e for e in excuses if e.case != selected]
    assert (single.module, single.case) == (IAC_STAGE, STEP_ITSELF) and "does not select" in single.why
    for module in {e.module for e in excuses}:
        tree = ast.parse((REPO / f"{module.replace('.', '/')}.py").read_text(encoding="utf-8"))
        guarded = [f.name for f in tree.body if isinstance(f, ast.FunctionDef) and f.name.startswith("test_") and any(
            isinstance(n, ast.Name) and n.id.endswith("needs_guard") for n in ast.walk(f))]
        assert guarded and all(selected in name or name == STEP_ITSELF.split("[")[0] for name in guarded), guarded


SYNTHETIC = """
import pytest
@pytest.mark.xfail(reason="quarantined", strict=False)
def test_fails(): assert False
@pytest.mark.xfail(reason="stopped before it ran", run=False)
def test_not_run(): assert False
def test_from_inside():
    pytest.xfail("from inside")
    assert False
@pytest.mark.skip(reason="later")
def test_skipped(): assert False
def test_passes(): pass
"""


@pytest.fixture
def real_pytest(monkeypatch):
    """The runner with its real pytest processes; this repository is neither read nor given a .git."""
    monkeypatch.setattr(release_gate, "ensure_repository", lambda *_: None)
    monkeypatch.setattr(release_gate, "_git", lambda *_: TREE)
    monkeypatch.setattr(release_gate, "_COMPILE_LEXICON", "pass")


def test_a_real_pytest_run_with_expected_failures_and_skips_is_red(tmp_path, monkeypatch, real_pytest):
    module = tmp_path / "test_synthetic.py"
    module.write_text(SYNTHETIC, encoding="utf-8")
    monkeypatch.setattr(release_gate, "_suite_paths", lambda: [str(module)])
    assert release_gate.run(environment="production", runs=1, out=tmp_path / "out", rehearsal=True) == 1
    (total,) = json.loads((tmp_path / "out" / "summary.json").read_text(encoding="utf-8"))["runs"]
    assert total == {"run": 1, "tests": 5, "failures": 3, "errors": 0, "skipped": 1, "unexcused": 1}


def test_a_real_pytest_run_of_skipped_tests_only_is_red(tmp_path, monkeypatch, real_pytest):
    module = tmp_path / "test_synthetic.py"
    module.write_text("import pytest\npytest.skip('no tool', allow_module_level=True)\n", encoding="utf-8")
    other = tmp_path / "test_other.py"
    other.write_text("import pytest\n@pytest.mark.skip(reason='x')\ndef test_a(): assert False\n", encoding="utf-8")
    monkeypatch.setattr(release_gate, "_suite_paths", lambda: [str(module), str(other)])
    assert release_gate.run(environment="production", runs=1, out=tmp_path / "out", rehearsal=True) == 1
    summary = json.loads((tmp_path / "out" / "summary.json").read_text(encoding="utf-8"))
    assert [f["suite"] for f in summary["failed"]] == [str(module), str(other)]


def test_the_clean_checkout_case_gets_the_tree_that_is_tested(tmp_path, monkeypatch):   # without it the case skips
    fake = _Pytest()
    _run(monkeypatch, tmp_path, fake)
    given = {argv[3]: env.get("SOLACE_CLEAN_CHECKOUT_TREE") for argv, env in fake.calls if "pytest" in argv}
    assert given.pop("tests/build") == TREE and set(given.values()) == {None}


def test_the_results_in_the_release_folder_are_no_file_of_the_release(tmp_path, monkeypatch):
    """The host writes them into the folder it tests, and tests/build scans every file there that git does not ignore."""
    folder = tmp_path / "release"
    folder.mkdir()
    (folder / "release.txt").write_text("a file of the release\n", encoding="utf-8")  # no module: a suite may import it from here
    listing = "import subprocess\ndef test_listing():\n    listed = subprocess.run(['git', '-C', %r, 'ls-files', '-co', " \
              "'--exclude-standard'], capture_output=True, text=True, check=True).stdout.split()\n" \
              "    assert listed == ['release.txt']\n" % str(folder)
    suites = [tmp_path / "test_first.py", tmp_path / "test_second.py"]  # the second one runs beside the first one's report
    for suite in suites:
        suite.write_text(listing, encoding="utf-8")
    monkeypatch.setattr(release_gate, "ROOT", folder)
    monkeypatch.setattr(release_gate, "_COMPILE_LEXICON", "pass")
    monkeypatch.setattr(release_gate, "_suite_paths", lambda: [str(suite) for suite in suites])
    code = release_gate.run(environment="production", runs=1, out=folder / "results", rehearsal=True)
    summary = json.loads((folder / "results" / "summary.json").read_text(encoding="utf-8"))
    assert code == 0 and summary["failed"] == [] and summary["runs"][0]["tests"] == 2


def test_a_gate_that_a_shell_put_in_the_background_gives_its_suites_a_working_ctrl_c(tmp_path, monkeypatch):
    """A shell starts a background job with SIGINT ignored; every suite inherits that, and the cases that break a program
    off with Ctrl-C wait for an end that never comes."""
    suite = tmp_path / "test_ctrl_c.py"
    suite.write_text("import signal\ndef test_ctrl_c():\n"
                     "    assert signal.getsignal(signal.SIGINT) is signal.default_int_handler\n", encoding="utf-8")
    monkeypatch.setattr(release_gate, "_COMPILE_LEXICON", "pass")
    monkeypatch.setattr(release_gate, "_suite_paths", lambda: [str(suite)])
    before = signal.signal(signal.SIGINT, signal.SIG_IGN)
    try:
        code = release_gate.run(environment="production", runs=1, out=tmp_path / "out", rehearsal=True)
    finally:
        signal.signal(signal.SIGINT, before)
    assert code == 0


# --------------------------------------------------------------------------- what may be called the gate


def _refused(monkeypatch, tmp_path, fake, **changes):
    monkeypatch.setattr(release_gate.subprocess, "run", fake)
    arguments = {"environment": "production", "runs": 2, "out": tmp_path / "out", "rev": REV, **changes}
    assert release_gate.run(**arguments) == 1
    assert not [argv for argv, _ in fake.calls if "pytest" in argv] and not (tmp_path / "out" / "summary.json").exists()


@pytest.mark.parametrize("changes, said", [
    ({"rev": "unrecorded"}, "--rev"), ({"rev": REV[:7]}, "--rev"), ({"rev": "main"}, "--rev"),
    ({"runs": 1}, "2 runs"), ({"runs": 3}, "2 runs")])
def test_a_run_without_a_commit_id_or_with_another_number_of_runs_is_no_gate(tmp_path, monkeypatch, capsys, changes, said):
    _refused(monkeypatch, tmp_path, _Pytest(), **changes)
    out = capsys.readouterr().out
    assert said in out and "--rehearsal" in out and "GATE ok" not in out


@pytest.mark.parametrize("head, changes, said", [("f" * 40, "", "another commit"), (REV, " M src/x.py\n", "changes"),
                                                 (REV, "?? conftest.py\n", "changes")])
def test_a_checkout_that_is_not_the_commit_is_no_gate(tmp_path, monkeypatch, capsys, head, changes, said):
    fake = _Pytest()
    fake.head, fake.changes = head, changes
    _refused(monkeypatch, tmp_path, fake)
    assert said in capsys.readouterr().out


def test_a_rehearsal_may_test_any_tree(tmp_path, monkeypatch):
    fake = _Pytest()
    fake.head, fake.changes = "f" * 40, " M src/x.py\n"
    monkeypatch.setattr(release_gate.subprocess, "run", fake)
    assert release_gate.run(environment="staging", runs=1, out=tmp_path, rehearsal=True) == 0
    assert json.loads((tmp_path / "summary.json").read_text(encoding="utf-8"))["label"] == "REHEARSAL"


def _real_commit(tmp_path):
    repo = tmp_path / "repo"
    (repo / "src").mkdir(parents=True)
    (repo / "src" / "code.py").write_text("x = 1\n", encoding="utf-8")
    (repo / ".gitignore").write_text(".venv\n.env\n__pycache__/\ndocker-compose.override.yml\n", encoding="utf-8")
    git = ["git", "-C", str(repo), "-c", "user.name=t", "-c", "user.email=t@localhost", "-c", "commit.gpgsign=false"]
    for arguments in (["init", "-q"], ["add", "-A"], ["commit", "-q", "-m", "synthetic"]):
        subprocess.run([*git, *arguments], check=True)
    rev = subprocess.run([*git, "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
    archive = tmp_path / f"{rev}.zip"
    subprocess.run([*git, "archive", "--format=zip", "-o", str(archive), rev], check=True)
    folder = tmp_path / "unpacked"
    with zipfile.ZipFile(archive) as packed:
        packed.extractall(folder)
    return repo, rev, archive, folder


def test_the_commit_of_a_real_checkout_is_checked_whatever_the_shell_says_of_git(tmp_path, monkeypatch):
    repo, rev, _, _ = _real_commit(tmp_path)
    monkeypatch.setattr(release_gate, "ROOT", repo)
    env = {**os.environ, "GIT_DIR": str(tmp_path / "elsewhere"), "GIT_INDEX_FILE": str(tmp_path / "no-index")}
    assert release_gate.why_no_gate(rev, 2, None, env) is None
    assert "another commit" in release_gate.why_no_gate(REV, 2, None, env)
    subprocess.run(["git", "-C", str(repo), "config", "status.showUntrackedFiles", "no"], check=True)
    (repo / "conftest.py").write_text("", encoding="utf-8")
    assert "changes" in release_gate.why_no_gate(rev, 2, None, env)


def test_a_folder_without_git_is_compared_with_the_archive_of_the_commit(tmp_path, monkeypatch):
    _, rev, archive, folder = _real_commit(tmp_path)
    monkeypatch.setattr(release_gate, "ROOT", folder)
    env = dict(os.environ)
    assert release_gate.why_no_gate(rev, 2, archive, env) is None
    assert "--archive" in release_gate.why_no_gate(rev, 2, None, env)
    assert "another commit" in release_gate.why_no_gate(REV, 2, archive, env)
    (tmp_path / "broken.zip").write_bytes(ZIP)
    for unreadable in ("no.zip", "broken.zip"):
        assert "could not be checked" in release_gate.why_no_gate(rev, 2, tmp_path / unreadable, env)
    (folder / "src" / "code.py").write_text("x = 2\n", encoding="utf-8")
    assert "src/code.py" in release_gate.why_no_gate(rev, 2, archive, env)
    (folder / "src" / "code.py").unlink()
    assert "src/code.py" in release_gate.why_no_gate(rev, 2, archive, env)


@pytest.fixture(params=["checkout", "unpacked"])
def of_the_commit(request, tmp_path, monkeypatch):
    """A folder of each kind that passes, with what the host makes before the run, and the question for the gate."""
    repo, rev, archive, folder = _real_commit(tmp_path)
    root = repo if request.param == "checkout" else folder
    monkeypatch.setattr(release_gate, "ROOT", root)
    (root / ".venv").mkdir()
    (root / ".venv" / "conftest.py").write_text("", encoding="utf-8")
    (root / "src" / "__pycache__").mkdir()
    (root / "src" / "__pycache__" / "code.cpython-312.pyc").write_bytes(b"x")

    def ask():
        return release_gate.why_no_gate(rev, 2, archive, dict(os.environ))

    assert ask() is None
    return root, ask


@pytest.mark.parametrize("name", ["conftest.py", "src/extra.py", "new/deep/test_x.py", ".env", "docker-compose.override.yml",
                                  "src/.venv/x.py", "src/__pycache__/conftest.py", "src/code.pyc"])
def test_a_file_that_the_commit_does_not_have_is_no_gate(of_the_commit, name):   # an ignored one changes a run too
    root, ask = of_the_commit
    (root / name).parent.mkdir(parents=True, exist_ok=True)
    (root / name).write_text("", encoding="utf-8")
    said = ask()
    assert said and (name in said or "changes" in said)


@pytest.mark.parametrize("target", ["folder", "file", "nothing"])
def test_a_link_that_the_commit_does_not_have_is_no_gate(of_the_commit, tmp_path, target):
    root, ask = of_the_commit
    (tmp_path / "folder").mkdir()
    (tmp_path / "file").write_text("", encoding="utf-8")
    (root / "src" / "linked").symlink_to(tmp_path / target)
    said = ask()
    assert said and ("src/linked" in said or "changes" in said)


def test_a_folder_that_cannot_be_listed_is_no_gate(of_the_commit, monkeypatch):
    root, ask = of_the_commit
    scandir = os.scandir

    def refuse(path):
        if Path(path) == root / "src":
            raise PermissionError(13, "refused")
        return scandir(path)

    monkeypatch.setattr(os, "scandir", refuse)
    assert "could not be checked" in ask()


@pytest.mark.parametrize("flag", ["--assume-unchanged", "--skip-worktree"])
def test_a_checkout_that_hides_a_change_from_git_status_is_no_gate(tmp_path, monkeypatch, flag):   # a sparse one too
    repo, rev, _, _ = _real_commit(tmp_path)
    monkeypatch.setattr(release_gate, "ROOT", repo)
    subprocess.run(["git", "-C", str(repo), "update-index", flag, "src/code.py"], check=True)
    (repo / "src" / "code.py").unlink()
    assert subprocess.run(["git", "-C", str(repo), "status", "--porcelain"], capture_output=True, check=True).stdout == b""
    assert "hides" in release_gate.why_no_gate(rev, 2, None, dict(os.environ))


def test_run_never_reads_a_report_of_an_earlier_run(tmp_path, monkeypatch):
    assert _run(monkeypatch, tmp_path, _Pytest())[0] == 0
    code, summary = _run(monkeypatch, tmp_path, _Pytest(_second_run_of("tests/clinical", None)))
    assert code == 1 and summary["ok"] is False


def test_run_drops_the_settings_of_the_shell_that_could_select_or_excuse_tests(tmp_path, monkeypatch):
    monkeypatch.setenv("PYTEST_ADDOPTS", "-k nothing")
    monkeypatch.setenv("SOLACE_E2E_REUSE", "1")
    monkeypatch.setenv("SOLACE_E2E_IGNORE_MANIFEST_SYNTHETIC", "1")
    monkeypatch.setenv("SOLACE_IMAGE_TAG", "gate-0123456")
    fake = _Pytest()
    _run(monkeypatch, tmp_path, fake)
    for argv, env in fake.calls:
        assert "PYTEST_ADDOPTS" not in env and "SOLACE_E2E_REUSE" not in env
        assert "SOLACE_E2E_IGNORE_MANIFEST_SYNTHETIC" not in env and env["SOLACE_IMAGE_TAG"] == "gate-0123456"
        if "pytest" in argv:
            assert env["PYTHONPATH"] == f"{REPO}{os.pathsep}{REPO / 'src'}" and env["TELEMETRY_ENABLED"] == "false"


def test_run_uploads_the_results_of_a_red_run_too_and_a_refused_upload_fails(tmp_path, monkeypatch):
    target = f"s3://{BUCKET}/gate/{REV}/results/"
    fake = _Pytest(_second_run_of("tests/clinical", (3, 1, 0, 1)))
    assert _run(monkeypatch, tmp_path / "red", fake, upload_to=target)[0] == 1
    assert fake.calls[-1][0] == ["aws", "s3", "cp", "--recursive", str(tmp_path / "red"), target, "--region", "us-east-1"]
    assert _run(monkeypatch, tmp_path / "green", _Pytest(upload=1), upload_to=target)[0] == 1


def test_a_rehearsal_is_labelled(tmp_path, monkeypatch):
    assert _run(monkeypatch, tmp_path, _Pytest(), rehearsal=True)[1]["label"] == "REHEARSAL"


def test_the_command_line_the_host_uses_is_accepted(tmp_path, monkeypatch):
    got = {}
    monkeypatch.setattr(release_gate, "run", lambda **kwargs: got.update(kwargs) or 0)
    (line,) = [l for l in release_gate.host_commands(REV, BUCKET, sha256=SHA, attempt=ATTEMPT) if "release_gate.py run" in l]
    assert release_gate.main(line.split("release_gate.py ", 1)[1].split()) == 0
    assert (got["environment"], got["runs"], got["rev"], got["rehearsal"]) == ("production", 2, REV, False)
    assert got["archive"] == Path(f"/tmp/{REV}.zip")


def test_the_script_starts_from_its_path():   # how the host and the wrapper call it
    done = subprocess.run([sys.executable, str(REPO / "scripts" / "test" / "release_gate.py"), "--help"],
                          capture_output=True, text=True, timeout=120, check=False,
                          env={k: v for k, v in os.environ.items() if k != "PYTHONPATH"})
    assert done.returncode == 0, done.stderr
    assert all(word in done.stdout for word in ("preflight", "remote", "run", "archive"))


# --------------------------------------------------------------------------- the unpacked archive


def _unpacked(tmp_path: Path) -> Path:
    root = tmp_path / "release"
    (root / ".venv").mkdir(parents=True)
    (root / ".venv" / "x").write_text("x", encoding="utf-8")
    (root / ".gitignore").write_text(".venv\n", encoding="utf-8")
    (root / "code.py").write_text("x = 1\n", encoding="utf-8")
    return root


def test_the_unpacked_archive_gets_a_throwaway_repository_for_the_tests_that_ask_git(tmp_path):
    root = _unpacked(tmp_path)
    release_gate.ensure_repository(root, dict(os.environ))

    def git(*args):
        return subprocess.run(["git", "-C", str(root), *args], capture_output=True, text=True, check=True).stdout

    assert git("ls-files").split() == [".gitignore", "code.py"]
    assert git("status", "--porcelain") == "" and len(git("log", "--format=%H").split()) == 1


@pytest.mark.parametrize("kind", ["directory", "file"])   # a clone has a directory, a worktree a file
def test_a_folder_that_has_a_repository_is_left_as_it_is(tmp_path, monkeypatch, kind):
    root = _unpacked(tmp_path)
    (root / ".git").mkdir() if kind == "directory" else (root / ".git").write_text("gitdir: x", encoding="utf-8")
    monkeypatch.setattr(release_gate.subprocess, "run", lambda *a, **k: pytest.fail("git was called"))
    release_gate.ensure_repository(root, {})


def test_run_makes_the_repository_before_the_first_suite_and_fails_closed_without_it(tmp_path, monkeypatch):
    def started(fake):   # reading the commit of the folder is no start
        return [argv for argv, _ in fake.calls if argv[0] != "git"]

    made = []
    monkeypatch.setattr(release_gate, "ensure_repository", lambda root, env: made.append((root, started(fake))))
    fake = _Pytest()
    assert _run(monkeypatch, tmp_path / "ok", fake)[0] == 0 and made == [(REPO, [])]

    def broken(root, env):
        raise subprocess.CalledProcessError(128, ["git"])

    monkeypatch.setattr(release_gate, "ensure_repository", broken)
    fake = _Pytest()
    monkeypatch.setattr(release_gate.subprocess, "run", fake)
    assert release_gate.run(environment="production", runs=2, out=tmp_path / "no", rev=REV) == 1
    assert started(fake) == [] and not (tmp_path / "no" / "summary.json").exists()


# --------------------------------------------------------------------------- the wrapper


def test_release_gate_wrapper_preflights_first_and_labels_rehearsals():
    script = (REPO / "scripts" / "test" / "release_gate.ps1").read_text(encoding="utf-8")
    assert script.index("release_gate.py preflight") < script.index("release_gate.py remote")
    assert "REHEARSAL" in script and ".venv\\Scripts\\python.exe" in script
    assert "--rehearsal" in script and script.index("if ($Rehearsal)") < script.index("release_gate.py preflight")
    # a stop of the preflight, or of the archive, ends the script: the next command never starts
    stop = "if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }"
    lines = [line.strip() for line in script.splitlines() if line.strip() and not line.strip().startswith("#")]
    for command in ("release_gate.py archive", "release_gate.py preflight"):
        (at,) = [i for i, line in enumerate(lines) if command in line.replace("\\", "/") and line.startswith("&")]
        assert lines[at + 1] == stop
    assert "exit $LASTEXITCODE" in script and "D:\\" not in script and script.isascii()


def test_two_full_runs_fit_into_the_time_of_the_command(tmp_path, monkeypatch):
    """A run that AWS ends early counts as failed, after a day's work. The wrapper can ask for more, up to 48 hours."""
    for function in (release_gate.remote, release_gate.send_command_request):
        assert inspect.signature(function).parameters["timeout_hours"].default == 24
    asked = {}
    monkeypatch.setattr(release_gate.GateClients, "from_profile", classmethod(lambda cls, *_: None))
    monkeypatch.setattr(release_gate, "remote", lambda _, **kwargs: asked.update(kwargs) or 0)
    assert release_gate.main(["remote", "--rev", REV]) == 0 and asked["timeout_hours"] == 24
    assert release_gate.main(["remote", "--rev", REV, "--timeout-hours", "48"]) == 0 and asked["timeout_hours"] == 48
    script = (REPO / "scripts" / "test" / "release_gate.ps1").read_text(encoding="utf-8")
    assert re.search(r"\[ValidateRange\(1, 48\)\]\s+\[int\]\$TimeoutHours = 24,", script)
    remote, = (line for line in script.splitlines() if "release_gate.py remote" in line)
    assert "--timeout-hours $TimeoutHours" in remote


# --------------------------------------------------------------------------- unconditional skips (WS-18.F2)


#: what pytest and unittest run before or after a case, beside the fixtures
_AROUND_A_CASE = re.compile(r"(setup|teardown)_(module|class|method|function)|(setUp|tearDown)(Class|Module)?"
                            r"|async(SetUp|TearDown)|pytest_runtest_(setup|call|teardown)")
_SKIP_CALLS = {"pytest.skip"}
_SKIP_ERRORS = {"unittest.SkipTest", "unittest.case.SkipTest", "pytest.skip.Exception"}
_SKIP_IF = {"pytest.mark.skipif": True, "unittest.skipIf": True, "unittest.skipUnless": False}


def _text(call: ast.expr) -> str:
    """The reason in a skip: the keyword, or else the first text argument."""
    if not isinstance(call, ast.Call):
        return ""
    values = [*(k.value for k in call.keywords if k.arg in ("reason", "msg")), *call.args]
    return next((v.value for v in values if isinstance(v, ast.Constant) and isinstance(v.value, str)), "")


def _returns(node: ast.AST) -> bool:
    """A ``return`` of this function itself, at any depth: what follows it does not always run."""
    inner = ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef | ast.Lambda
    return isinstance(node, ast.Return) or (
        not isinstance(node, inner) and any(_returns(child) for child in ast.iter_child_nodes(node)))


def _unconditional_skips(source: str) -> list[tuple[str, str]]:
    """``(name, reason)`` of every skip that no condition guards: a marker, or a skip that always runs in a module, a
    test, a fixture or a setup or teardown. A helper that a test calls is not followed."""
    tree = ast.parse(source)
    imported: dict[str, str] = {}   # the name in this module -> the full name
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported |= {a.asname: a.name for a in node.names if a.asname}
        elif isinstance(node, ast.ImportFrom):
            imported |= {a.asname or a.name: f"{node.module}.{a.name}" for a in node.names}
    markers = {t.id: node.value for node in tree.body if isinstance(node, ast.Assign)
               for t in node.targets if isinstance(t, ast.Name)}   # later = pytest.mark.skip(...)
    found: list[tuple[str, str]] = []

    def _name(node: ast.expr) -> str:
        head, dot, rest = ast.unparse(node.func if isinstance(node, ast.Call) else node).partition(".")
        return imported.get(head, head) + dot + rest

    def _marks(name: str, nodes: list[ast.expr]) -> None:
        for node in nodes:
            node = markers.get(node.id, node) if isinstance(node, ast.Name) else node
            kind = _name(node)
            if kind in _SKIP_IF:   # a text is a condition that pytest evaluates, so only another constant decides here
                given = [*node.args, *(k.value for k in node.keywords if k.arg == "condition")] \
                    if isinstance(node, ast.Call) else []
                condition = given[0] if given else None
                if not isinstance(condition, ast.Constant) or isinstance(condition.value, str) \
                        or bool(condition.value) is not _SKIP_IF[kind]:
                    continue
            elif kind not in ("pytest.mark.skip", "unittest.skip"):
                continue
            found.append((name, _text(node)))

    def _calls(name: str, body: list[ast.stmt]) -> None:
        for statement in body:   # direct statements only: what is under ``if`` or ``try`` has a condition
            value = getattr(statement, "value", None)
            if isinstance(value, ast.Call) and (_name(value) in _SKIP_CALLS or _name(value).endswith(".skipTest")):
                found.append((name, _text(value)))
            elif isinstance(statement, ast.Raise) and statement.exc and _name(statement.exc) in _SKIP_ERRORS:
                found.append((name, _text(statement.exc)))
            elif isinstance(statement, ast.With | ast.AsyncWith) and not any(
                    re.search(r"(?i)(raises|suppress)$", _name(item.context_expr)) for item in statement.items):
                _calls(name, statement.body)
            if _returns(statement):
                return

    _calls("<module>", tree.body)
    for node in ast.walk(tree):
        if isinstance(node, ast.ClassDef | ast.FunctionDef | ast.AsyncFunctionDef):
            _marks(node.name, node.decorator_list)
            if not isinstance(node, ast.ClassDef) and (
                    node.name.startswith("test_") or _AROUND_A_CASE.fullmatch(node.name)
                    or any(_name(d) in ("pytest.fixture", "pytest_asyncio.fixture") for d in node.decorator_list)):
                _calls(node.name, node.body)
        elif isinstance(node, ast.Assign | ast.AnnAssign) and node.value is not None:
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            if any(isinstance(t, ast.Name) and t.id == "pytestmark" for t in targets):
                _marks("<module>", node.value.elts if isinstance(node.value, ast.List | ast.Tuple) else [node.value])
        elif isinstance(node, ast.keyword) and node.arg == "marks":  # pytest.param(..., marks=...)
            _marks("<param>", node.value.elts if isinstance(node.value, ast.List | ast.Tuple) else [node.value])
    return found


@pytest.mark.parametrize(("source", "expected"), [
    ("@pytest.mark.skip(reason='later')\ndef test_a(): pass", [("test_a", "later")]),
    ("class TestA:\n    @pytest.mark.skip\n    def test_a(self): pass", [("test_a", "")]),
    ("@pytest.mark.skip('later')\nclass TestA: pass", [("TestA", "later")]),
    ("@unittest.skip('later')\ndef test_a(): pass", [("test_a", "later")]),
    ("@pytest.mark.skipif(True, reason='later')\ndef test_a(): pass", [("test_a", "later")]),
    ("pytestmark = [pytest.mark.skip(reason='later')]", [("<module>", "later")]),
    ("P = [pytest.param(1, marks=pytest.mark.skip(reason='later'))]", [("<param>", "later")]),
    ("pytest.skip('later', allow_module_level=True)", [("<module>", "later")]),
    ("def test_a():\n    pytest.skip('later')", [("test_a", "later")]),
    ("@pytest.mark.skipif(sys.platform == 'win32', reason='posix')\ndef test_a(): pass", []),
    ("def test_a():\n    if not docker():\n        pytest.skip('no docker')", []),
    ("def _need_docker():\n    pytest.skip('called under a condition')", []),
    ('S = "@pytest.mark.skip\\ndef test_a(): pass"', []),
    ("@pytest.fixture\ndef db():\n    pytest.skip('later')", [("db", "later")]),
    ("@pytest.fixture(autouse=True)\ndef db():\n    pytest.skip('later')\n    yield", [("db", "later")]),
    ("@pytest_asyncio.fixture\nasync def db():\n    pytest.skip('later')", [("db", "later")]),
    ("from pytest import fixture\n@fixture\ndef db():\n    pytest.skip('later')", [("db", "later")]),
    ("class TestA:\n    def setup_method(self):\n        pytest.skip('later')", [("setup_method", "later")]),
    ("def setup_module():\n    pytest.skip('later')", [("setup_module", "later")]),
    ("class A(TestCase):\n    def setUp(self):\n        self.skipTest('later')", [("setUp", "later")]),
    ("class A(TestCase):\n    async def asyncSetUp(self):\n        self.skipTest('later')", [("asyncSetUp", "later")]),
    ("def pytest_runtest_setup(item):\n    pytest.skip('later')", [("pytest_runtest_setup", "later")]),
    ("from pytest import skip\ndef test_a():\n    skip('later')", [("test_a", "later")]),
    ("from pytest import skip as no\ndef test_a():\n    no('later')", [("test_a", "later")]),
    ("import pytest as pt\n@pt.mark.skip(reason='later')\ndef test_a(): pass", [("test_a", "later")]),
    ("from pytest import mark\n@mark.skip(reason='later')\ndef test_a(): pass", [("test_a", "later")]),
    ("from unittest import skip\n@skip('later')\ndef test_a(): pass", [("test_a", "later")]),
    ("later = pytest.mark.skip(reason='later')\n@later\ndef test_a(): pass", [("test_a", "later")]),
    ("def test_a():\n    raise unittest.SkipTest('later')", [("test_a", "later")]),
    ("from unittest import SkipTest\ndef test_a():\n    raise SkipTest", [("test_a", "")]),
    ("def test_a():\n    raise pytest.skip.Exception('later')", [("test_a", "later")]),
    ("@unittest.skipIf(True, 'later')\ndef test_a(): pass", [("test_a", "later")]),
    ("@unittest.skipUnless(False, 'later')\ndef test_a(): pass", [("test_a", "later")]),
    ("def test_a():\n    with stack():\n        pytest.skip('later')", [("test_a", "later")]),
    ("@pytest.fixture\ndef db():\n    if docker():\n        return 1\n    pytest.skip('no docker')", []),
    ("@pytest.fixture\ndef db():\n    def f(): return 1\n    pytest.skip('later')", [("db", "later")]),
    ("def test_a():\n    with pytest.raises(pytest.skip.Exception):\n        pytest.skip('expected')", []),
    ("@pytest.mark.skipif('sys.platform == \"win32\"', reason='posix')\ndef test_a(): pass", []),
    ("def skip(text): ...\ndef test_a():\n    skip('not the one of pytest')", []),
], ids=["marker", "bare-marker", "class", "unittest", "skipif-true", "module-mark", "param", "module-call",
        "test-body", "condition", "conditional-call", "helper", "text", "fixture", "fixture-options", "async-fixture",
        "imported-fixture", "setup-method", "setup-module", "setUp-skipTest", "asyncSetUp", "runtest-hook",
        "imported-skip", "renamed-skip", "renamed-pytest", "imported-mark", "imported-unittest-skip", "named-marker",
        "SkipTest", "bare-SkipTest", "skip-exception", "skipIf-true", "skipUnless-false", "with", "after-a-return",
        "after-an-inner-return", "expected-skip", "condition-as-text", "own-skip"])
def test_the_finder_of_unconditional_skips(source, expected):
    assert _unconditional_skips(source) == expected


def _suite_sources() -> set[str]:
    """The Python files where a skip of a planned suite can stand: its modules, conftest files and helpers, the conftest
    files above it, and the shared fixtures of ``solace_testing``."""
    roots = [s.suite for s in release_gate.plan(environment="staging", runs=1)] + ["src/solace_testing"]
    found = set()
    for path in REPO.rglob("*.py"):
        parts = path.relative_to(REPO).parts
        name = "/".join(parts)
        if any(p.startswith(".") for p in parts):
            continue
        if any(name == r or name.startswith(r + "/") for r in roots) or (
                parts[-1] == "conftest.py" and any(r.startswith("/".join((*parts[:-1], ""))) for r in roots)):
            found.add(name)
    return found


def test_the_sources_of_a_planned_suite_are_its_modules_and_the_shared_fixtures():
    found = _suite_sources()
    assert {"tests/conftest.py", "tests/bootstrap/conftest.py", "src/solace_testing/fixtures.py",
            "tests/e2e/crisis_phrases_e2e.py", "services/notification-service/tests/test_api.py"} <= found
    assert _repo_test_dirs() <= found and not any(f.startswith((".", "docs/")) for f in found)


def test_every_unconditional_skip_of_a_planned_suite_is_excused():
    """The gate fails on a skip that ``EXCUSED_SKIPS`` does not name, so one that always happens blocks it for good."""
    unexcused = []
    for path in sorted(_suite_sources()):
        module = path.removesuffix(".py").replace("/", ".")
        for name, reason in _unconditional_skips((REPO / path).read_text(encoding="utf-8-sig")):
            if not any(e.module == module and e.reason == reason and e.case in name
                       for e in release_gate.EXCUSED_SKIPS):
                unexcused.append(f"{path}::{name}: {reason}")
    assert unexcused == []
