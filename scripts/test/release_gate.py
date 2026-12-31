"""The release gate (MVP-039, WS-05.19; D-25): every suite twice, in the strict profile, on the AWS staging host.

    python scripts/test/release_gate.py preflight [--profile P]
    python scripts/test/release_gate.py remote --rev COMMIT [--profile P] [--environment E] [--timeout-hours N] [--out DIR]
    python scripts/test/release_gate.py run --environment E --runs N --out DIR [--rev COMMIT] [--archive ZIP]
                                            [--upload-to URI] [--rehearsal]
    python scripts/test/release_gate.py archive --rev COMMIT [--out DIR]

``preflight`` and ``remote`` run on the operator's workstation with the profile of the existing IAM user, ``run`` on
the staging host (``remote`` starts it through SSM). ``preflight`` only reads. A stop prints ``STOP D-25: <check>
<code>`` and returns 3; the gate then waits for the owner and never falls back to local Docker. The host gets the
commit as an archive with its checksum, never a clone, a key or a secret. Only check names, error codes, statuses,
counts and names of tests and files are printed.

A skipped test fails the gate unless ``EXCUSED_SKIPS`` names it, and an xfail marker excuses nothing. ``run`` tests only
the commit it is given, in a fresh checkout or a freshly unpacked archive: an added file stops it, an ignored one too. A
``--rehearsal`` may test any folder; its result never counts.

Exit codes: 0 passed; 1 failed; 2 bad arguments; 3 the preflight stopped.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import signal
import subprocess
import sys
import time
import uuid
import xml.etree.ElementTree as ElementTree
import zipfile
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any, Final

ROOT: Final = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.ci.run_suites import _BASE, _COMPILE_LEXICON  # noqa: E402
from scripts.ci.suites import SUITES  # noqa: E402

GATE_STACK: Final = "solace-staging"
GATE_REGION: Final = "us-east-1"
GATE_PROFILE: Final = "medcodex-local"
GATE_ACCOUNT: Final = "253025918446"
GATE_ENVIRONMENTS: Final = ("staging", "production")
GATE_RUNS: Final = 2
GATE_WAVE: Final = "5"
#: two full runs; an estimate until a rehearsal has measured them (AUD-WS-05-2). The document takes at most 48
TIMEOUT_HOURS: Final = 24
DOCUMENT: Final = "AWS-RunShellScript"
DEFAULT_OUT: Final = Path.home() / "solace-release"
POLL_SECONDS: Final = 60
STOP, FAILED = 3, 1
_POLICIES = ("SolaceStagingDeployerForMedCodexLocal, SolaceStagingRolesForMedCodexLocal and "
             "SolaceStagingHostForMedCodexLocal", "solace-staging-boundary")
_UV = "/usr/local/bin/uv"
_HOST_DIR = "/opt/solace-release"
_LOCK = "/run/solace-release-gate.lock"
#: one strict stack wants about 8 GB, and the tests around it some more
_FREE_KB = 12 * 1024 * 1024
#: the gate ends itself so long before AWS does: what AWS ends has no time to clean up
_SPARE_SECONDS = 1800
#: the containers of the host, and which of them a gate has made: tests/e2e, tests/deploy and tests/bootstrap start compose projects solace-<name>,
#: and what runs an image of a gate keeps that image. The projects solace and solace-drill are the product and its drill.
_CONTAINERS = """docker ps -a --format '{{.ID}}|{{.Label "com.docker.compose.project"}}|{{.Image}}|{{.Names}}' | awk -F'|' """
_OF_A_GATE = r'$2 != "solace" && $2 != "solace-drill" && ($2 ~ /^solace-/ || $3 ~ /^solace\/[^:]*:gate-/ || $4 ~ /^solace-e2e-/)'
_OF_A_PROJECT = """--filter label=com.docker.compose.project --format '{{.Name}}|{{.Label "com.docker.compose.project"}}' | awk -F'|' """
#: what a gate leaves behind on the host: its stacks, its images, its folder, its archive. Nothing here may reach the project
#: solace, whose stopped containers and volumes stay. deploy.md, "When a gate was cut off", has the same lines.
CLEAN_UP: Final = (
    "docker ps -aq --filter name=solace-e2e- | xargs -r docker rm -f -v >/dev/null",
    f"{_CONTAINERS}'{_OF_A_GATE} {{print $1}}' | xargs -r docker rm -f -v >/dev/null",
    *(f"docker {kind} ls {_OF_A_PROJECT}'$2 ~ /^solace-/ && $2 != \"solace-drill\" {{print $1}}' | xargs -r docker {kind} rm >/dev/null"
      for kind in ("volume", "network")),
    "docker images --filter reference='solace/*:gate-*' --format '{{.Repository}}:{{.Tag}}' | xargs -r docker rmi >/dev/null",
    f"rm -rf {_HOST_DIR} /tmp/{'?' * 40}.zip",  # noqa: S108 - the archive of a gate, on the host
)
_COUNTED = ("tests", "failures", "errors", "skipped")
_WAITING = ("Pending", "InProgress", "Delayed", "Cancelling")


@dataclass(frozen=True)
class Excuse:
    """A skip that does not fail the gate: this module, exactly this reason, and why the gate can do without it.

    ``case`` is the part of the test's name that the ``why`` depends on; empty when it holds for the whole module.
    """

    module: str
    reason: str
    why: str
    case: str = ""


#: Reviewed one by one. A new entry needs a Ruling: any other skipped test fails the gate.
EXCUSED_SKIPS: Final = (
    Excuse("tests.scripts.test_append_commit_cmds", "needs PowerShell to parse the generated script",
           "a tool for the owner's Windows workstation; it is no part of the product"),
    Excuse("tests.scripts.test_append_commit_cmds",
           "runs the script the way the owner does: Windows PowerShell with a .cmd fake git",
           "a tool for the owner's Windows workstation; it is no part of the product"),
    # the CI job selects its cases with `-k cfn_guard`: a case without that in its name runs nowhere
    Excuse("tests.deploy.test_mvp_043_cfn_template", "cfn-guard not installed locally; WS-01 runs it in make ci-local",
           "the CI job 'IaC lint' runs these cases and fails when one is skipped; PRR.md needs that job green", "cfn_guard"),
    Excuse("tests.build.test_mvp_043_iac_lint_stage", "cfn-guard not installed; the iac job of CI runs it",
           "the CI job 'IaC lint' runs these cases and fails when one is skipped; PRR.md needs that job green", "cfn_guard"),
    Excuse("tests.build.test_mvp_043_iac_lint_stage", "cfn-guard not installed; the iac job of CI runs it",
           "the CI job does not select this case, because the case starts that job's own step: it shows that the step "
           "passes with cfn-guard, and so does the green job that PRR.md needs",
           "test_the_planted_fault_step_passes_only_when_no_case_skips[True]"),
    Excuse("services.safety_service.tests.test_mvp_086_ml_extras_parity",
           "could not import 'vaderSentiment': No module named 'vaderSentiment'",
           "an optional library that no lock and no image has; the detection runs without it"),
)


@dataclass
class GateClients:
    sts: Any
    cfn: Any
    ssm: Any
    iam: Any
    s3: Any

    @classmethod
    def from_profile(cls, profile: str, region: str) -> GateClients:
        """The profile's own credentials: no static key and no secret is ever passed in."""
        import boto3  # only the workstation needs it; no AWS call happens at import time

        session = boto3.Session(profile_name=profile, region_name=region)
        return cls(*(session.client(name) for name in ("sts", "cloudformation", "ssm", "iam", "s3")))


class _Stop(Exception):
    """One check of the preflight failed: the check and a code or a decision, never a message."""


def _code(error: Exception) -> str:
    """The AWS error code, or else the class name. A message can name an ARN or a path, so none is printed."""
    response = getattr(error, "response", None)
    code = response.get("Error", {}).get("Code") if isinstance(response, dict) else None
    return code or type(error).__name__


def _call(check: str, operation: Callable[..., Any], **arguments: Any) -> Any:
    try:
        return operation(**arguments)
    except Exception as error:  # whatever went wrong, the answer is unknown: stop
        raise _Stop(f"{check} {_code(error)}") from None


def _outputs(clients: GateClients, stack: str) -> tuple[str, str]:
    stacks = _call("describe_stacks", clients.cfn.describe_stacks, StackName=stack)["Stacks"]
    outputs = {o["OutputKey"]: o["OutputValue"] for o in (stacks[0].get("Outputs", []) if stacks else [])}
    for name in ("InstanceId", "ArtifactBucketName"):
        if not outputs.get(name):
            raise _Stop(f"describe_stacks missing output {name}")
    return outputs["InstanceId"], outputs["ArtifactBucketName"]


def _simulate(clients: GateClients, caller: str, instance: str, bucket: str) -> None:
    # the deployer policy scopes by tag and by account, so a simulation without them reports a denial that is not real
    tagged = [{"ContextKeyName": "ssm:resourceTag/Project", "ContextKeyValues": [GATE_STACK], "ContextKeyType": "string"}]
    ours = [{"ContextKeyName": "aws:ResourceAccount", "ContextKeyValues": [GATE_ACCOUNT], "ContextKeyType": "string"}]
    checks = (
        (["ssm:SendCommand"], f"arn:aws:ec2:{GATE_REGION}:{GATE_ACCOUNT}:instance/{instance}", tagged),
        (["ssm:SendCommand"], f"arn:aws:ssm:{GATE_REGION}::document/{DOCUMENT}", []),
        (["ssm:GetCommandInvocation"], "*", []),
        (["s3:PutObject", "s3:GetObject"], f"arn:aws:s3:::{bucket}/artifacts/*", ours),
        (["s3:GetObject"], f"arn:aws:s3:::{bucket}/gate/*", ours),
        (["s3:ListBucket"], f"arn:aws:s3:::{bucket}", []),
    )
    for actions, resource, context in checks:
        results = _call("simulate_principal_policy", clients.iam.simulate_principal_policy, PolicySourceArn=caller,
                        ActionNames=actions, ResourceArns=[resource], ContextEntries=context)["EvaluationResults"]
        if not results:
            raise _Stop(f"simulate_principal_policy {actions[0]} no result")
        for result in results:
            if result["EvalDecision"] != "allowed":
                raise _Stop(f"simulate_principal_policy {result['EvalActionName']} {result['EvalDecision']}")


def _stopped(reason: str) -> None:
    print(f"STOP D-25: {reason}")
    print(f"Check that the policies {_POLICIES[0]} are attached to the gate user and that {_POLICIES[1]} exists, "
          "and that the stack is up (DEPLOY.md). The gate waits for the owner; it never falls back to local Docker.")


def _preflight(clients: GateClients, stack: str) -> tuple[str, str]:
    identity = _call("get_caller_identity", clients.sts.get_caller_identity)
    if identity.get("Account") != GATE_ACCOUNT:
        raise _Stop("get_caller_identity wrong account")
    instance, bucket = _outputs(clients, stack)
    found = _call("describe_instance_information", clients.ssm.describe_instance_information,
                  Filters=[{"Key": "InstanceIds", "Values": [instance]}])["InstanceInformationList"]
    ping = found[0].get("PingStatus", "unknown") if found else "not managed by SSM"
    if ping != "Online":
        raise _Stop(f"describe_instance_information {ping}")
    _simulate(clients, identity["Arn"], instance, bucket)
    return instance, bucket


def preflight(clients: GateClients, *, stack: str = GATE_STACK) -> int:
    try:
        _preflight(clients, stack)
    except _Stop as stop:
        _stopped(str(stop))
        return STOP
    print("preflight passed: stack, host and permissions")
    return 0


# --------------------------------------------------------------------------- the commit and the command for the host


def _checked(value: str, pattern: str, what: str) -> str:
    """Every value that reaches a root shell on the host or a path is matched whole first."""
    if not re.fullmatch(pattern, value):
        raise ValueError(f"{what} is not valid")
    return value


def _rev(rev: str) -> str:
    return _checked(rev, r"[0-9a-f]{40}", "the commit id (40 hex digits)")


def archive_command(rev: str, *, out: Path = DEFAULT_OUT) -> list[str]:
    """``git archive`` of one commit, with the line ends as stored (DEPLOY.md section 5)."""
    return ["git", "-C", str(ROOT), "-c", "core.autocrlf=false", "-c", "core.eol=lf", "archive", "--format=zip",
            "-o", str(Path(out) / f"{_rev(rev)}.zip"), rev]


def _new_attempt() -> str:
    return uuid.uuid4().hex


def _results(rev: str, attempt: str) -> str:
    """One folder of the bucket per command: a command that fails early never shows the results of an earlier one."""
    return f"gate/{_rev(rev)}/results/{_checked(attempt, r'[0-9a-f]{32}', 'the attempt')}/"


def _late(timeout_hours: int) -> str:
    """Why a gate ended itself, and what helps."""
    return "the time of the gate is over" + (". Repeat it with -TimeoutHours 48" if timeout_hours < 48 else
                                             ", and 48 hours are the most that AWS allows. Ask the person who helps you")


def host_commands(rev: str, bucket: str, *, sha256: str, attempt: str, environment: str = "production",
                  timeout_hours: int = TIMEOUT_HOURS) -> list[str]:
    """The shell lines the host runs as root. ``set -eu`` first: the first failure ends the command."""
    _rev(rev)
    _checked(bucket, r"[a-z0-9][a-z0-9.-]{1,61}[a-z0-9]", "the bucket name")
    _checked(sha256, r"[0-9a-f]{64}", "the checksum")
    _checked(environment, "|".join(GATE_ENVIRONMENTS), "the environment")
    archive, release = f"/tmp/{rev}.zip", f"{_HOST_DIR}/{rev}"
    results = f"s3://{bucket}/{_results(rev, attempt)}"
    late = f"stop '{_late(timeout_hours)}'"
    return [
        "set -eu",
        "export HOME=/root",
        "SAID= AT=",
        # AWS shows the first 8,000 characters of the error output only, and one build writes more: the reason of a stop goes to the bucket too
        f"stop() {{ SAID=1; echo \"STOP: $1\" >&2; echo \"STOP: $1\" | aws s3 --region {GATE_REGION} cp - {results}stop.txt --only-show-errors || "
        "echo 'the reason could not be sent to the bucket' >&2; }",
        "test -f /opt/solace-staging-ready || { stop '/opt/solace-staging-ready is missing'; exit 3; }",
        # everything that this shell starts holds the lock too, so it is free only when the whole gate is gone. The host script holds
        # it while it starts the product
        f"exec 9>{_LOCK}",
        "flock -n 9 || { stop 'another release gate runs on this host, or the product is being started. Wait until it ends'; exit 3; }",
        # the end-to-end suites start a second strict stack, and the host has no memory for two
        "STACK=$(docker ps -q --filter label=com.docker.compose.project=solace) || { stop 'docker does not answer on this host'; exit 1; }",
        "test -z \"$STACK\" || { stop 'the stack runs on this host. Stop the services in order "
        "(docs/runbooks/deploy.md), then everything with docker compose stop'; exit 3; }",
        f"UNTIL=$(($(date +%s) + {timeout_hours * 3600 - _SPARE_SECONDS}))",
        f"clean_up() {{ cd /; {'; '.join(CLEAN_UP)}; }}",
        # an earlier gate that was cut off still has its memory. An image or a volume that stays costs room only, and does not end this one
        "set +e; clean_up; set -e",
        f"OLD=$({_CONTAINERS}'{_OF_A_GATE} {{print $4}}' | paste -s -d ' ' - | cut -c1-150)",
        "test -z \"$OLD\" || { stop \"docker cannot remove what an earlier gate left on this host: $OLD. Restart the host, then repeat the gate\"; exit 3; }",
        f"test ! -e {_HOST_DIR} || {{ stop 'the folder of an earlier gate cannot be removed: {_HOST_DIR}'; exit 3; }}",
        f"awk '/^MemAvailable:/ && $2 >= {_FREE_KB} {{ enough = 1 }} END {{ exit !enough }}' /proc/meminfo || "
        "{ stop \"less than 12 GB of memory is free on this host, and the gate starts a whole stack. "
        "What still runs: $(docker ps --format '{{.Names}}' | paste -s -d ' ' - | cut -c1-150)\"; exit 3; }",
        # what a broken gate has so far tells why; `run` uploads by itself when it ends
        "finish() { code=$?; trap '' INT TERM HUP; set +e; if [ $code = 0 ] || [ -n \"$SAID\" ]; then :; "
        f"elif [ $code = 124 ] || [ $(date +%s) -ge $UNTIL ]; then {late}; "
        f"elif [ ! -e {release}/results/summary.json ]; then stop \"the gate broke off while $AT. The end of its output (ssm-output) tells why\"; fi; "
        f"[ $code = 0 ] || [ ! -d {release}/results ] || aws s3 --region {GATE_REGION} cp --recursive {release}/results {results} --only-show-errors; "
        "clean_up; exit $code; }",
        "trap finish EXIT",
        "trap 'exit 1' INT TERM HUP",
        # /tmp of Amazon Linux is memory, and the runs keep whole backups in their temporary folders
        f"export TMPDIR={_HOST_DIR}/tmp",
        "AT='it fetched the archive of the commit'",
        f"mkdir -p {_HOST_DIR}/tmp {release}",
        f"aws s3 cp s3://{bucket}/artifacts/{rev}.zip {archive} --region {GATE_REGION}",
        # whoever holds the deployer's keys can write to the bucket: compare before anything is unpacked
        f"echo '{sha256}  {archive}' | sha256sum -c -",
        f"unzip -q {archive} -d {release}",
        f"cd {release}",
        "AT='it installed the Python packages'",
        f"{_UV} venv .venv --python python3.12",
        f"{_UV} pip sync --python .venv/bin/python --require-hashes requirements-dev.lock",
        # the suites run the images that are built and probed here, and leave the tag of the host's own stack (dev) alone
        f"export SOLACE_IMAGE_TAG=gate-{rev[:7]}",
        "AT='it built the images'",
        f".venv/bin/python scripts/ci/build_images.py --all --tag gate-{rev[:7]} --context . --probe",
        # `timeout 0` would be no limit
        f"LEFT=$((UNTIL - $(date +%s))); [ $LEFT -gt 60 ] || {{ {late}; exit 3; }}",
        "AT='it ran the suites'",
        f"timeout --kill-after=60 $LEFT .venv/bin/python scripts/test/release_gate.py run --environment {environment} --runs {GATE_RUNS} "
        f"--out results --rev {rev} --archive {archive} --upload-to {results}",
    ]


def send_command_request(rev: str, instance_id: str, bucket: str, *, sha256: str, attempt: str,
                         environment: str = "production", timeout_hours: int = TIMEOUT_HOURS) -> dict[str, Any]:
    if not 1 <= timeout_hours <= 48:  # the document takes at most 48 hours
        raise ValueError("timeout_hours must be from 1 to 48")
    return {
        "DocumentName": DOCUMENT,
        "InstanceIds": [instance_id],
        "Parameters": {"commands": host_commands(rev, bucket, sha256=sha256, attempt=attempt,
                                                 environment=environment, timeout_hours=timeout_hours),
                       "executionTimeout": [str(timeout_hours * 3600)]},
        # the inline output is cut at 24,000 characters
        "OutputS3BucketName": bucket,
        "OutputS3KeyPrefix": f"gate/{rev}/ssm-output/",
    }


def _reasons(text: str) -> list[str]:
    return [line for line in text.splitlines() if re.fullmatch(r"STOP: [ -~]{1,300}", line)]


def _wait(clients: GateClients, command: str, instance: str, *, timeout_s: int, sleep: Callable[[float], None],
          stops: list[str] | None = None, late: str = "") -> str:
    """The last status of the command. ``stops`` gets the reasons that the host gave for a stop of its own, as far as AWS shows them, and
    ``late`` when the host ended the command for its time."""
    status, errors = "unknown", 0
    for _ in range(timeout_s // POLL_SECONDS + 1):
        sleep(POLL_SECONDS)
        try:
            answer = clients.ssm.get_command_invocation(CommandId=command, InstanceId=instance)
            status = answer["Status"]
        except Exception as error:  # the invocation appears a little after the send; a poll may be throttled
            errors += 1
            if errors >= 10:
                print(f"get_command_invocation failed 10 times in a row: {_code(error)}")
                return "unknown"
            continue
        errors = 0
        if status not in _WAITING:
            if stops is not None:       # texts of host_commands; every other line of the host could hold anything
                stops += _reasons(answer.get("StandardErrorContent", "")) or ([f"STOP: {late}"] if late and answer.get("ResponseCode") == 124 else [])
            return status
    return status


def _download(clients: GateClients, bucket: str, prefix: str, target: Path) -> None:
    pages = clients.s3.get_paginator("list_objects_v2").paginate(Bucket=bucket, Prefix=prefix)
    for page in pages:
        for item in page.get("Contents", []):
            relative = PurePosixPath(item["Key"].removeprefix(prefix))
            if relative.is_absolute() or ".." in relative.parts or "\\" in str(relative) or ":" in str(relative):
                print("a result key that leaves the result folder was left out")
                continue
            path = target.joinpath(*relative.parts)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(clients.s3.get_object(Bucket=bucket, Key=item["Key"])["Body"].read())


def _green(summary: Any, rev: str, environment: str) -> bool:
    """Two runs of this commit and environment: tests ran, none failed or skipped unexcused, equal counts."""
    try:
        runs = summary["runs"]
        return (summary["ok"] is True and summary["failed"] == [] and summary["label"] == "GATE"
                and summary["rev"] == rev and summary["environment"] == environment
                and [r["run"] for r in runs] == [1, 2]
                and all(r["tests"] > r["skipped"] >= 0 and r["failures"] == 0 and r["errors"] == 0
                        and r["unexcused"] == 0 for r in runs)
                and all(runs[0][key] == runs[1][key] for key in ("tests", "skipped")))
    except (KeyError, TypeError):
        return False


def remote(clients: GateClients, *, rev: str, stack: str = GATE_STACK, timeout_hours: int = TIMEOUT_HOURS,
           environment: str = "production", out: Path = DEFAULT_OUT, sleep: Callable[[float], None] = time.sleep) -> int:
    """Ship the commit, run the gate on the host, fetch the results. 0 only for two green runs of equal size."""
    _rev(rev)
    try:
        instance, bucket = _preflight(clients, stack)
    except _Stop as stop:
        _stopped(str(stop))
        return STOP
    out = Path(out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    try:
        kind = subprocess.run(["git", "-C", str(ROOT), "cat-file", "-t", rev], capture_output=True, text=True,
                              check=True).stdout.strip()
        if kind != "commit":
            print(f"the gate runs from a commit, not from a {kind}")
            return FAILED
        subprocess.run(archive_command(rev, out=out), check=True)
        archive = out / f"{rev}.zip"
        sha256 = hashlib.sha256(archive.read_bytes()).hexdigest()
        with archive.open("rb") as body:
            clients.s3.put_object(Bucket=bucket, Key=f"artifacts/{rev}.zip", Body=body)
        print(f"uploaded the archive of {rev}, sha256 {sha256}")
        attempt = _new_attempt()
        command = clients.ssm.send_command(**send_command_request(
            rev, instance, bucket, sha256=sha256, attempt=attempt, environment=environment, timeout_hours=timeout_hours
        ))["Command"]["CommandId"]
        print(f"command {command} sent; output under gate/{rev}/ssm-output/")
        # an hour more than the host's own limit, for the delivery and the upload of the output
        stops: list[str] = []
        status = _wait(clients, command, instance, timeout_s=(timeout_hours + 1) * 3600, sleep=sleep, stops=stops, late=_late(timeout_hours))
        target = out / rev / command  # a new folder here too: no summary of an earlier command is ever read
        _download(clients, bucket, _results(rev, attempt), target)
        if (reason := target / "stop.txt").is_file():
            stops += _reasons(reason.read_text(encoding="utf-8", errors="replace"))
        summary_file = target / "summary.json"
        summary = json.loads(summary_file.read_text(encoding="utf-8")) if summary_file.is_file() else None
    except Exception as error:
        print(f"the gate failed: {_code(error)}")
        return FAILED
    passed = status == "Success" and _green(summary, rev, environment)
    counts = [tuple(r.get(key) for key in _COUNTED) for r in (summary or {}).get("runs", [])]
    print(f"command status {status}; ({', '.join(_COUNTED)}) per run: {counts}; results in {target}")
    for line in dict.fromkeys(stops):
        print(f"the host says: {line}")
    if status not in ("Success", "Failed"):
        print(f"The command {command} did not end by itself. It may still run on the host, or have left a whole stack there. Look on the host, as root, "
              "with docs/runbooks/deploy.md, \"When a gate was cut off\". Only when no gate runs any more:")
        for line in CLEAN_UP:
            print(f"  {line}")
    print("GATE PASSED" if passed else "GATE FAILED")
    return 0 if passed else FAILED


# --------------------------------------------------------------------------- run (on the host, or a rehearsal)


@dataclass(frozen=True)
class Step:
    run: int
    suite: str
    argv: list[str]
    env: dict[str, str]


def _realinfra_paths() -> list[str]:
    """One process per directory of tests/realinfra, read from the disk so that a new one cannot be left out."""
    base = ROOT / "tests" / "realinfra"
    found = [p for p in base.iterdir() if p.is_dir() and any(p.rglob("test_*.py"))] + list(base.glob("test_*.py"))
    return sorted(f"tests/realinfra/{p.name}" for p in found)


def _suite_paths() -> list[str]:
    paths = [s.path for s in SUITES] + _realinfra_paths() + ["tests/migrations", "tests/build", "tests/e2e"]
    return list(dict.fromkeys(paths))


def plan(*, environment: str, runs: int = GATE_RUNS, out: Path = Path("results")) -> list[Step]:
    """Every suite of every run, each in its own pytest process, with no marker filter."""
    _checked(environment, "|".join(GATE_ENVIRONMENTS), "the environment")
    if runs < 1:
        raise ValueError("runs must be at least 1")
    common = {"ENVIRONMENT": "test", "TELEMETRY_ENABLED": "false", "SOLACE_REQUIRE_REALINFRA": "1",
              "PYTHONPATH": f"{ROOT}{os.pathsep}{ROOT / 'src'}"}
    e2e = {"SOLACE_E2E_PROFILE": "strict", "SOLACE_E2E_ENVIRONMENT": environment, "SOLACE_BARRIER_WAVE": GATE_WAVE}
    steps = []
    for run_no in range(1, runs + 1):
        for suite in _suite_paths():
            report = Path(out).resolve() / f"run{run_no}" / f"{suite.removesuffix('.py').replace('/', '__')}.xml"
            # --runxfail: a test marked xfail counts as if it had no marker (xfail_strict leaves strict=False alone)
            argv = [sys.executable, "-m", "pytest", suite, *_BASE, "--runxfail", f"--junitxml={report}"]
            steps.append(Step(run_no, suite, argv, {**common, **(e2e if suite == "tests/e2e" else {})}))
    return steps


def _base_env() -> dict[str, str]:
    """The shell's environment without anything that could select tests or excuse one (PYTEST_*, SOLACE_*)."""
    return {name: value for name, value in os.environ.items()
            if name == "SOLACE_IMAGE_TAG" or not name.upper().startswith(("SOLACE_", "PYTEST_"))}


@dataclass(frozen=True)
class Report:
    counts: dict[str, int]
    skipped: frozenset[str]
    unexcused: tuple[str, ...]


def _excused(module: str, name: str, skip: ElementTree.Element) -> bool:
    return skip.get("type") == "pytest.skip" and any(
        skip.get("message") == e.reason and f"{module}.".startswith(f"{e.module}.") and e.case in name
        for e in EXCUSED_SKIPS)


def _read(path: Path) -> Report | None:
    try:
        suites = list(ElementTree.parse(path).getroot().iter("testsuite"))  # noqa: S314 - our own file
        if not suites:
            return None
        counts = {key: sum(int(s.get(key, "0")) for s in suites) for key in _COUNTED}
    except (OSError, ElementTree.ParseError, ValueError):
        return None
    skips = [(case.get("classname", ""), case.get("name", ""), skip)
             for s in suites for case in s.iter("testcase") for skip in case.iter("skipped")]
    unexcused = [f"{module}::{name}" for module, name, skip in skips if not _excused(module, name, skip)]
    unexcused += ["a skip without a name"] * (counts["skipped"] - len(skips))  # counted, but no case says why
    return Report(counts, frozenset(f"{module}::{name}" for module, name, _ in skips), tuple(unexcused))


def _why(returncode: int, report: Report | None, before: Report | None) -> str | None:
    if report is None:
        return f"no report (exit {returncode})"
    counts = report.counts
    if returncode != 0 or counts["failures"] or counts["errors"]:
        return f"exit {returncode}, {counts['failures']} failures, {counts['errors']} errors"
    if report.unexcused:
        more = f" and {len(report.unexcused) - 5} more" if len(report.unexcused) > 5 else ""
        return f"{len(report.unexcused)} skipped without an excuse: {', '.join(report.unexcused[:5])}{more}"
    if counts["tests"] <= counts["skipped"]:
        return "no test ran"
    if before is not None and counts["tests"] != before.counts["tests"]:
        return f"test count changed from {before.counts['tests']} to {counts['tests']}"
    if before is not None and report.skipped != before.skipped:
        return f"other tests are skipped than in run 1: {', '.join(sorted(report.skipped ^ before.skipped)[:5])}"
    return None


def _git(root: Path, env: Mapping[str, str], *arguments: str) -> str:
    """The answer of git about ``root``, whatever repository the shell's GIT_* variables name."""
    env = {name: value for name, value in env.items() if not name.upper().startswith("GIT_")}
    return subprocess.run(["git", "-C", str(root), *arguments], env=env, capture_output=True, text=True,
                          check=True).stdout.strip()


def _files(root: Path) -> set[str]:
    """Every file and link of the folder, ignored ones too, but not its ``.git``, its ``.venv`` and Python's bytecode."""
    def unreadable(error: OSError) -> None:
        raise error  # os.walk would leave the folder out without a word

    found = set()
    for folder, folders, files in os.walk(root, onerror=unreadable):
        here = Path(folder)
        if here == root:  # a worktree has a .git file, and .venv may be a link
            folders[:] = [name for name in folders if name not in (".git", ".venv")]
            files = [name for name in files if name != ".git"]
        links = [name for name in folders if (here / name).is_symlink()]  # os.walk does not enter them
        found.update((here / name).relative_to(root).as_posix() for name in (*files, *links)
                     if not (here.name == "__pycache__" and name.endswith(".pyc")))
    return found


def why_no_gate(rev: str, runs: int, archive: Path | None, env: Mapping[str, str]) -> str | None:
    """What keeps a run from being the gate: it must be two runs of exactly the files of the commit ``rev``."""
    if not re.fullmatch(r"[0-9a-f]{40}", rev):
        return "--rev must be a full commit id (40 hex digits)"
    if runs != GATE_RUNS:
        return f"the gate is {GATE_RUNS} runs"
    try:
        if (ROOT / ".git").exists():
            if _git(ROOT, env, "rev-parse", "HEAD") != rev:
                return "the checkout is at another commit than --rev"
            if _git(ROOT, env, "status", "--porcelain", "--untracked-files=normal"):
                return "the checkout has changes that are not in the commit"
            if any(not line.startswith("H ") for line in _git(ROOT, env, "ls-files", "-v").splitlines()):
                return "the checkout hides files from git status (sparse, skip-worktree or assume-unchanged)"
            committed = set(_git(ROOT, env, "ls-tree", "-r", "-z", "--name-only", "HEAD").split("\0"))
        elif archive is None:
            return "a folder without .git needs --archive, the zip that `release_gate.py archive` made of the commit"
        else:
            with zipfile.ZipFile(archive) as packed:
                if packed.comment.decode("ascii", "replace") != rev:  # git archive writes the commit id there
                    return "the archive is of another commit than --rev"
                for item in packed.infolist():
                    path = ROOT / item.filename
                    if not item.is_dir() and not (path.is_file() and path.read_bytes() == packed.read(item)):
                        return f"{item.filename} is not as in the commit"
                committed = set(packed.namelist())
        added = sorted(_files(ROOT) - committed)
        if added:  # a conftest.py, an .env or a docker-compose.override.yml changes what is tested
            return f"{len(added)} files are not in the commit: {', '.join(added[:5])}"
    except (OSError, subprocess.CalledProcessError, zipfile.BadZipFile) as error:
        return f"the commit could not be checked ({_code(error)})"
    return None


def ensure_repository(root: Path, env: dict[str, str]) -> None:
    """Tests of tests/build, tests/deploy and tests/scripts ask git, and the host has an archive without ``.git``.

    Such a folder gets a throwaway repository with one commit of its files, ignored ones left out. A folder that has a
    ``.git`` is never touched.
    """
    if (root / ".git").exists():
        return
    git = ["git", "-C", str(root), "-c", "user.name=release-gate", "-c", "user.email=release-gate@localhost",
           "-c", "commit.gpgsign=false", "-c", "core.autocrlf=false", "-c", "core.hooksPath=/dev/null"]
    for arguments in (["init", "-q"], ["add", "-A"], ["commit", "-q", "-m", "release gate"]):
        subprocess.run([*git, *arguments], env=env, check=True)


def run(*, environment: str, runs: int = GATE_RUNS, out: Path, upload_to: str | None = None, rev: str = "unrecorded",
        rehearsal: bool = False, archive: Path | None = None) -> int:
    """Run the plan, write ``<out>/summary.json``, upload the results.

    1 on any failure, unexcused skip or change of a count, and before the first test when this cannot be the gate.
    """
    out = Path(out).resolve()
    steps = plan(environment=environment, runs=runs, out=out)
    base = _base_env()
    refused = None if rehearsal else why_no_gate(rev, runs, archive, base)
    if refused:
        print(f"this run cannot be the gate: {refused}. For a trial add --rehearsal; its result never counts.")
        return FAILED
    try:
        ensure_repository(ROOT, base)  # before the results folder, which is no part of the release
        tree = _git(ROOT, base, "rev-parse", "HEAD^{tree}")
    except (OSError, subprocess.CalledProcessError) as error:
        print(f"the gate failed: no repository for the release folder ({_code(error)})")
        return FAILED
    out.mkdir(parents=True, exist_ok=True)
    # on the host the results lie in the folder under test: no test that lists or scans the release may see them
    (out / ".gitignore").write_text("*\n", encoding="utf-8")
    (out / "summary.json").unlink(missing_ok=True)
    # without the compiled lexicon every process that screens spends some 20 s on it (WS-12.F4)
    subprocess.run([sys.executable, "-c", _COMPILE_LEXICON], env={**base, **steps[0].env}, cwd=str(ROOT))
    # a shell starts a background job with SIGINT ignored, and the suites that send Ctrl-C would inherit that
    if signal.getsignal(signal.SIGINT) is signal.SIG_IGN:
        signal.signal(signal.SIGINT, signal.default_int_handler)
    totals = [{"run": n, **dict.fromkeys((*_COUNTED, "unexcused"), 0)} for n in range(1, runs + 1)]
    first: dict[str, Report] = {}
    failed = []
    for step in steps:
        path = Path(step.argv[-1].split("=", 1)[1])
        path.unlink(missing_ok=True)  # a report of an earlier run must never stand for this one
        # the clean-checkout case of tests/build skips without a tree
        extra = {"SOLACE_CLEAN_CHECKOUT_TREE": tree} if step.suite == "tests/build" else {}
        returncode = subprocess.run(step.argv, env={**base, **step.env, **extra}, cwd=str(ROOT)).returncode
        report = _read(path)
        counts = {**report.counts, "unexcused": len(report.unexcused)} if report else {"errors": 1}
        for key, value in counts.items():
            totals[step.run - 1][key] += value
        why = _why(returncode, report, first.get(step.suite))
        if step.run == 1 and report:
            first[step.suite] = report
        if why:
            failed.append({"run": step.run, "suite": step.suite, "why": why})
        print(f"run {step.run} {'FAIL' if why else 'PASS'} {step.suite}{f': {why}' if why else ''}", flush=True)
    summary = {"rev": rev, "environment": environment, "label": "REHEARSAL" if rehearsal else "GATE",
               "ok": not failed, "runs": totals, "failed": failed}
    (out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    for total in totals:
        print(f"run {total['run']}: {total['tests']} tests, {total['failures']} failures, {total['errors']} errors, "
              f"{total['skipped']} skipped ({total['unexcused']} without an excuse)")
    print(f"{summary['label']} {'ok' if summary['ok'] else 'NOT ok'}")
    code = 0 if summary["ok"] else FAILED
    if upload_to:  # red results too: they are what tells why. The host uploads with its instance role.
        if subprocess.run(["aws", "s3", "cp", "--recursive", str(out), upload_to, "--region", GATE_REGION]).returncode:
            print("the upload of the results failed")
            code = FAILED
    return code


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = ap.add_subparsers(dest="command", required=True)
    pre, rem, gate, arc = (commands.add_parser(name) for name in ("preflight", "remote", "run", "archive"))
    for parser in (pre, rem):
        parser.add_argument("--profile", default=GATE_PROFILE)
    for parser in (rem, arc):
        parser.add_argument("--rev", required=True)
        parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    rem.add_argument("--environment", choices=GATE_ENVIRONMENTS, default="production")
    rem.add_argument("--timeout-hours", type=int, choices=range(1, 49), default=TIMEOUT_HOURS, metavar="N")
    gate.add_argument("--environment", choices=GATE_ENVIRONMENTS, required=True)
    gate.add_argument("--runs", type=int, choices=range(1, 11), default=GATE_RUNS, metavar="N")
    gate.add_argument("--out", type=Path, required=True)
    gate.add_argument("--rev", default="unrecorded")
    gate.add_argument("--archive", type=Path, help="the zip this folder was unpacked from, when it has no .git")
    gate.add_argument("--upload-to")
    gate.add_argument("--rehearsal", action="store_true")
    args = ap.parse_args(argv)

    if args.command == "run":
        return run(environment=args.environment, runs=args.runs, out=args.out, upload_to=args.upload_to, rev=args.rev,
                   rehearsal=args.rehearsal, archive=args.archive)
    if args.command in ("remote", "archive") and not re.fullmatch(r"[0-9a-f]{40}", args.rev):
        ap.error("--rev must be a full commit id (40 hex digits)")
    if args.command == "archive":
        args.out.mkdir(parents=True, exist_ok=True)
        return 1 if subprocess.run(archive_command(args.rev, out=args.out)).returncode else 0
    try:
        clients = GateClients.from_profile(args.profile, GATE_REGION)
    except Exception as error:
        _stopped(f"profile {_code(error)}")
        return STOP
    if args.command == "preflight":
        return preflight(clients)
    return remote(clients, rev=args.rev, timeout_hours=args.timeout_hours, environment=args.environment, out=args.out)


if __name__ == "__main__":
    sys.exit(main())
