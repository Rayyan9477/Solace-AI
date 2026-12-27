"""The restore drill of a release: lose the database of a running stack, restore it, prove what came back (MVP-039, WS-05.17).

    python -m scripts.test.restore_drill --project <p> --env-file <run dir>/e2e.env --compose-file <f>... --out <report.json>

TEST ONLY. It destroys the Postgres volume of the project. So it runs only on a strict stack of the e2e harness: the env file
must lie in a run directory of scripts/test/gen_e2e_env.py, and the project must be a ``solace-e2e-`` one. The monthly drill
on a real host is the one of docs/runbooks/backup-restore.md, beside the running stack.

    seed      a patient with data in every store and an acknowledged crisis episode; the checksum of each of their rows in
              ``TABLES``; the end of the audit chain
    backup    ``backup backup-now``, and the ``backup_target`` line of ``backup status``
    write     a memory every few seconds, until the WAL with the first one is archived and for 2 minutes after that. The drill
              never ends a WAL file itself, so the loss that it measures is one that a real accident would have
    destroy   kill postgres and the agent without a warning (a clean stop would save the last WAL), stop the rest, and remove
              the volume
    restore   ``backup restore-latest``, which refuses a hole in the WAL
    start     postgres alone, and the rows are read before a service can change them; then everything in new containers,
              until /ready
    compare   the checks below. Among them: a new base backup of the restored database, without which a second loss is not
              covered, and every service that ran before runs again, Alertmanager too

The report: ``checks`` (name: bool; a check that was not reached is false), ``rpo_seconds`` (from the newest memory that came
back to the loss), ``rto_seconds`` (from the start of the restore to /ready on all services), ``backup_target`` and, for a local
one, ``target_note`` (D-25), ``failed_step``, and times and counts. It holds no id of a person and no text, and it is printed
too, because the run directory goes with the stack. Exit code: 0 passed, 1 failed, 2 refused before anything was touched.

After it the published ports of the stack are other ones (``Stack.reattach``).
"""
from __future__ import annotations

import argparse
import asyncio
import json
import re
import secrets
import subprocess
import sys
import time
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from solace_testing.e2e import (
    ENV_FILE_NAME,
    MVP_SERVICES,
    ROOT,
    RUN_MARKER,
    Stack,
    StackConfig,
    TestUser,
    attach_stack,
    audit_verify,
    make_user,
    new_email,
    provision_clinician,
    read_env_file,
    running_services,
    seed_user_everywhere,
    sign_in,
    wait_ready,
)
from tests.e2e.crisis_phrases_e2e import CRISIS_PHRASES

FRAGMENT = "docker-compose.backup.yml"
PROJECT_PREFIX = "solace-e2e-"
VOLUME = "postgres_data"
# table: (its key, the column of the person)
TABLES = {"users": ("id", "id"), "memory_records": ("id", "user_id"), "audit_events": ("chain_seq", "subject_user_id"),
          "crisis_alerts": ("alert_id", "user_id")}
CHECKS = (*(f"checksum_{table}" for table in TABLES), "post_backup_rows", "profile_decrypts", "audit_chain", "backed_up_again",
          "all_running", "rpo_met", "rto_met")
TARGET_NOTE = ("the drill used the local encrypted-volume target, because the deployer policy for the S3 target was not yet "
               "attached (D-25)")

RPO_LIMIT_S = 900               # D-09
RTO_LIMIT_S = 14_400
WRITE_S = 120.0                 # after the first memory is archived
MARKER_EVERY_S = 5.0
ARCHIVED_WITHIN_S = 600.0       # archive_timeout is 300 s
QUIET_S = 35.0                  # longer than the re-page delay of the test overlay
QUIET_WITHIN_S = 300.0
POLL_S = 5.0
BACKUP_TIMEOUT_S = 900.0
STOP_TIMEOUT_S = 300.0
READY_WITHIN_S = 900.0
NEW_BACKUP_WITHIN_S = 900.0
PHONE = "+15555550123"


class DrillError(Exception):
    """What the drill found wrong; the text names steps and tables only."""


class _Refused(Exception):  # noqa: N818 - control flow: nothing was touched, exit code 2
    pass


@dataclass(frozen=True)
class _Marker:
    id: str
    sent_at: float          # before the request
    answered_at: float      # after the commit


def _iso(at: float) -> str:
    return datetime.fromtimestamp(at, UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def _docker(*args: str) -> str:
    # S603, S607: a docker argv list (no shell) of this module's own arguments; docker's errors name volumes and containers only
    done = subprocess.run(["docker", *args], capture_output=True, text=True, timeout=120, check=False)  # noqa: S603, S607
    if done.returncode != 0:
        raise DrillError(f"docker {' '.join(args[:2])} exited {done.returncode}: {done.stderr.strip()}")
    return done.stdout


def _value(text: str, name: str) -> str:
    """The value of ``name=value`` in the output of a backup command."""
    found = re.search(rf"(?:^|\s){name}=(\S+)", text)
    if found is None:
        raise DrillError(f"the backup command printed no {name}")
    return found[1]


class Drill:
    """One drill on one running stack. ``run`` may raise; ``report`` is complete all the same."""

    def __init__(self, config: StackConfig) -> None:
        self.config = config
        self.checks = dict.fromkeys(CHECKS, False)
        self.facts: dict[str, Any] = {"rpo_seconds": None, "rto_seconds": None, "failed_step": None}
        self.markers: list[_Marker] = []
        self._stack: Stack = None  # type: ignore[assignment]  # set in run

    @contextmanager
    def _step(self, name: str) -> Iterator[None]:
        print(f"{_iso(time.time())} {name}", file=sys.stderr, flush=True)
        self.facts["failed_step"] = name
        yield
        self.facts["failed_step"] = None

    def run(self) -> None:
        self._stack = attach_stack(self.config)
        ran = running_services(self._stack)
        with self._step("seed"):
            patient, name, before, tip = self._seed()
        with self._step("backup"):
            self._back_up()
        with self._step("write"):
            writer = self._write()
        with self._step("destroy"):
            destroyed_at = self._destroy()
        with self._step("restore"):
            began = time.time()
            done = self._backup("restore-latest", timeout=RTO_LIMIT_S)
            recovered_to = _value(done, "recovered_to")
            self.facts.update(restore_seconds=int(_value(done, "restore_seconds")), restored_backup_id=_value(done, "backup_id"),
                              recovered_to=recovered_to)
        with self._step("start"):
            after, came_back = self._start(patient, writer)
            ready_at = time.time()
        with self._step("compare"):
            for table, rows in before.items():
                self.checks[f"checksum_{table}"] = rows.items() <= after[table].items()
            self._compare_markers(came_back, datetime.fromisoformat(recovered_to).timestamp(), destroyed_at)
            self.facts["rto_seconds"] = round(ready_at - began)
            self.checks["rto_met"] = ready_at - began <= RTO_LIMIT_S
            self.checks["profile_decrypts"] = asyncio.run(self._profile_name(patient)) == name
            self.checks["audit_chain"] = audit_verify(self._stack, expect_tip=tip)["ok"]
            self.checks["backed_up_again"] = self._wait(self._is_backed_up, NEW_BACKUP_WITHIN_S)
            missing = sorted(ran - running_services(self._stack))       # last: one that stops again and again has stopped by now
            self.facts["not_running"], self.checks["all_running"] = missing, not missing

    def report(self) -> dict[str, Any]:
        return {**self.facts, "checks": self.checks}

    # ------------------------------------------------------------------------------------------------ the steps

    def _seed(self) -> tuple[TestUser, str, dict[str, dict[str, str]], tuple[int, str]]:
        name = f"Drill {secrets.token_hex(6)}"
        patient = asyncio.run(self._patient(name))
        before = self._settled_rows(patient)
        empty = [table for table, rows in before.items() if not rows]
        if empty:
            raise DrillError(f"no row in {', '.join(empty)}, so the comparison would prove nothing")
        chain = audit_verify(self._stack)
        if not chain["ok"] or not chain["checked"]:
            raise DrillError("the audit chain does not verify before the drill")
        return patient, name, before, (chain["tip_seq"], chain["tip_hash"])

    async def _patient(self, name: str) -> TestUser:
        """A patient with a crisis episode that a clinician has acknowledged: an open one is paged again, which changes its row."""
        patient = await make_user(self._stack, display_name=name)
        clinician = await asyncio.to_thread(provision_clinician, self._stack, new_email("clin"), PHONE, on_call=False,
                                            assign=patient.id)
        seeded = await seed_user_everywhere(self._stack, patient, crisis_text=CRISIS_PHRASES["abuse"])
        answer = await self._stack.edge("POST", f"/api/v1/notifications/crisis-alerts/{seeded['alert_id']}/acknowledge",
                                        token=clinician.access_token)
        if answer.status_code != 200:
            raise DrillError(f"acknowledge: HTTP {answer.status_code}")
        return patient

    def _settled_rows(self, patient: TestUser) -> dict[str, dict[str, str]]:
        """The rows once they have stopped to change: the services still write after their answers."""
        rows, since, deadline = self._rows(patient), time.time(), time.time() + QUIET_WITHIN_S
        while time.time() - since < QUIET_S:
            if time.time() > deadline:
                raise DrillError("the rows of the patient do not come to rest")
            time.sleep(POLL_S)
            now = self._rows(patient)
            if now != rows:
                rows, since = now, time.time()
        return rows

    def _rows(self, user: TestUser) -> dict[str, dict[str, str]]:
        """``{table: {key: checksum of the whole row}}`` of what is stored of the user, read as the superuser."""
        return {table: {row["id"]: row["checksum"] for row in self._stack.sql(
            # S608: the names are those of TABLES
            f"SELECT r.{key}::text AS id, md5(r::text) AS checksum FROM {table} r WHERE r.{owner} = :'p1'::uuid",  # noqa: S608
            str(user.id))} for table, (key, owner) in TABLES.items()}

    def _backup(self, command: str, *, timeout: float = BACKUP_TIMEOUT_S) -> str:
        return self._stack.compose("run", "--rm", "-T", "backup", command, timeout=timeout).stdout

    def _status(self) -> subprocess.CompletedProcess:
        return self._stack.compose("run", "--rm", "-T", "backup", "status", check=False, timeout=BACKUP_TIMEOUT_S)

    def _is_backed_up(self) -> bool:
        return self._status().returncode == 0

    def _back_up(self) -> None:
        target = _value(self._status().stdout, "backup_target")      # its exit code is for the end of the drill
        self.facts["backup_target"] = target
        if target == "local":
            self.facts["target_note"] = TARGET_NOTE
        done = self._backup("backup-now")
        self.facts.update(backup_id=_value(done, "backup_id"), backup_completed_at=_value(done, "completed_at"))

    def _write(self) -> TestUser:
        writer = asyncio.run(make_user(self._stack))        # a user of after the backup, with a token that lasts long enough
        self._mark(writer)
        [first] = self._stack.sql("SELECT pg_walfile_name(pg_current_wal_insert_lsn()) AS wal")
        deadline, until = time.time() + ARCHIVED_WITHIN_S, None
        while until is None or time.time() < until:
            time.sleep(MARKER_EVERY_S)
            self._mark(writer)
            if until is not None:
                continue
            [last] = self._stack.sql("SELECT last_archived_wal AS wal FROM pg_stat_archiver")
            # the first 24 characters: the file of a base backup has the name of its segment and more
            if last["wal"] is not None and last["wal"][:24] >= first["wal"]:
                until = time.time() + WRITE_S
            elif time.time() > deadline:
                raise DrillError(f"no WAL was archived within {ARCHIVED_WITHIN_S:g}s")
        return writer

    def _mark(self, writer: TestUser) -> None:
        sent_at = time.time()
        answer = self._stack.call("memory-service", "POST", "/api/v1/memory/store", timeout=60.0,
                                  headers={"Authorization": f"Bearer {writer.access_token}"},
                                  json={"user_id": str(writer.id), "content": f"restore drill, memory {len(self.markers) + 1}",
                                        "tier": "tier_5_semantic", "retention_category": "long_term"})
        if answer.status != 201:
            raise DrillError(f"memory store: HTTP {answer.status}")
        self.markers.append(_Marker(answer.json["record_id"], sent_at, time.time()))

    def _destroy(self) -> float:
        [volume] = _docker("volume", "ls", "-q", "--filter", f"label=com.docker.compose.project={self.config.project}",
                           "--filter", f"label=com.docker.compose.volume={VOLUME}").split() or [None]
        if volume is None:
            raise DrillError("the project has no Postgres volume")
        self._stack.compose("kill", "postgres", "pg-backup", timeout=STOP_TIMEOUT_S)
        destroyed_at = time.time()
        self.facts["destroyed_at"] = _iso(destroyed_at)
        self._stack.compose("stop", timeout=STOP_TIMEOUT_S)
        self._stack.compose("rm", "-sf", "postgres", "pg-backup", timeout=STOP_TIMEOUT_S)
        _docker("volume", "rm", volume)
        return destroyed_at

    def _start(self, patient: TestUser, writer: TestUser) -> tuple[dict[str, dict[str, str]], set[str]]:
        self._stack.compose("up", "-d", "--wait", "postgres", timeout=READY_WITHIN_S)
        after, came_back = self._rows(patient), set(self._rows(writer)["memory_records"])
        # new containers, as the runbook says and as on a new host
        self._stack.compose("up", "-d", "--no-build", "--force-recreate", timeout=READY_WITHIN_S)
        self._stack = attach_stack(self.config)
        for service in MVP_SERVICES:
            wait_ready(self._stack, service, READY_WITHIN_S)
        return after, came_back

    # ------------------------------------------------------------------------------------------------ the checks

    def _compare_markers(self, came_back: set[str], recovered_to: float, destroyed_at: float) -> None:
        """The memories that came back must be the first ones without a hole, and all that were stored by ``recovered_to``."""
        back = [marker.id in came_back for marker in self.markers]
        promised = [marker.id for marker in self.markers if marker.answered_at <= recovered_to]
        self.checks["post_backup_rows"] = any(back) and back == sorted(back, reverse=True) and came_back.issuperset(promised)
        self.facts["markers"] = {"written": len(back), "recovered": sum(back)}
        # none came back: the base backup is all there is
        newest = max((marker.sent_at for marker in self.markers if marker.id in came_back),
                     default=datetime.fromisoformat(self.facts["backup_completed_at"]).timestamp())
        self.facts["rpo_seconds"] = round(destroyed_at - newest)
        self.checks["rpo_met"] = destroyed_at - newest <= RPO_LIMIT_S

    async def _profile_name(self, patient: TestUser) -> str | None:
        """The name in the patient's profile, after a new login: Redis kept the old sessions, and they would prove less."""
        tokens = await sign_in(self._stack, patient)
        profile = await self._stack.edge("GET", "/api/v1/users/me", site="auth", token=tokens["access_token"])
        return profile.json()["display_name"] if profile.status_code == 200 else None

    @staticmethod
    def _wait(done: Callable[[], bool], timeout: float) -> bool:
        deadline = time.time() + timeout
        while not done():
            if time.time() > deadline:
                return False
            time.sleep(POLL_S)
        return True


def _config(args: argparse.Namespace) -> StackConfig:
    """The stack that the arguments name; :class:`_Refused` when it is not a strict one of the harness."""
    env_file = args.env_file.resolve()
    if env_file.name != ENV_FILE_NAME or not env_file.is_file() or not (env_file.parent / RUN_MARKER).is_file():
        raise _Refused(f"the env file must be the {ENV_FILE_NAME} of an e2e run dir (scripts.test.gen_e2e_env): the drill destroys "
                       "the database")
    if not args.project.startswith(PROJECT_PREFIX):
        raise _Refused(f"the project must be one of the harness ({PROJECT_PREFIX}<lane>)")
    if FRAGMENT not in {Path(path).name for path in args.compose_file}:
        raise _Refused(f"without {FRAGMENT} nothing is backed up")
    if args.out.resolve().is_relative_to(ROOT):
        raise _Refused("the report must be written outside the repository")
    return StackConfig("strict", read_env_file(env_file).get("ENVIRONMENT", ""), run_dir=env_file.parent, project=args.project,
                       compose_files=args.compose_file)     # ValueError when the run is not a strict one


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m scripts.test.restore_drill",
                                     description="Destroy and restore the database of an e2e stack. TEST ONLY.")
    parser.add_argument("--project", required=True, metavar="P")
    parser.add_argument("--env-file", required=True, type=Path, metavar="PATH", help=f"<run dir>/{ENV_FILE_NAME}")
    parser.add_argument("--compose-file", required=True, action="append", metavar="F", help="repeat it for each file, in order")
    parser.add_argument("--out", required=True, type=Path, metavar="PATH", help="the JSON report")
    try:
        args = parser.parse_args(argv)
    except SystemExit as exc:  # --help (0) or a usage error (2), already reported on stderr
        return exc.code if isinstance(exc.code, int) else 2
    try:
        drill = Drill(_config(args))
    except (_Refused, ValueError) as exc:
        print(f"restore_drill: refused: {exc}", file=sys.stderr)
        return 2
    try:
        drill.run()
    except Exception as exc:
        # The errors of the harness and of this module show no secret and no row. Of any other only the type is safe.
        known = type(exc).__module__.startswith(("solace_testing.", __name__)) or isinstance(exc, AssertionError | TimeoutError)
        step = drill.facts["failed_step"] = drill.facts["failed_step"] or "attach"
        print(f"restore_drill: {step} failed: {type(exc).__name__}{f': {exc}' if known else ''}", file=sys.stderr)
    report = drill.report()
    text = json.dumps(report, indent=2)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(text + "\n", encoding="utf-8")
    print(text, flush=True)
    return 0 if all(report["checks"].values()) else 1      # a step that failed leaves its checks false


if __name__ == "__main__":
    raise SystemExit(main())
