"""The restore drill on a small world: it passes when everything comes back, and names what did not (MVP-039, WS-05.17).

The world is a database with write-ahead log: a restore brings back what was written up to the last archived segment, and a
segment ends every five minutes. A defect is one thing that this world does wrong. The live drill is
tests/e2e/test_w4_enterprise.py.
"""
from __future__ import annotations

import json
import re
from datetime import UTC, datetime
from itertools import groupby
from pathlib import Path
from subprocess import CompletedProcess
from types import SimpleNamespace
from uuid import uuid4

import httpx
import pytest

from scripts.test import restore_drill as drill
from solace_testing import e2e

REPO = Path(__file__).resolve().parents[2]
START = 1_798_000_000.0
SEGMENT_S = 300.0       # archive_timeout
PROJECT = "solace-e2e-zzut"
SECRET = "a text that must not be shown"
TIP = {"ok": True, "first_bad_seq": None, "checked": 5, "tip_seq": 5, "tip_hash": "ab" * 32}


def _iso(at: float) -> str:
    return datetime.fromtimestamp(at, UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


class _World:
    def __init__(self, defect: str):
        self.defect, self.now = defect, START
        self.rows: dict[tuple[str, str, str], str] = {}                      # (table, owner, id) -> content
        self.log: list[tuple[float, tuple[str, str, str], str]] = []          # the write-ahead log
        self.segments = [START]                                               # when each segment ended
        self.up, self.volume, self.backup, self.done = True, True, None, []
        self.names: dict[str, str] = {}
        self.sql_seen: list[str] = []
        self.restored_at = None

    # ------------------------------------------------------------------------------------------------ time and database

    def pass_time(self, seconds: float) -> None:
        self.now += seconds
        while self.up and self.now - self.segments[-1] >= SEGMENT_S:
            self.segments.append(self.segments[-1] + SEGMENT_S)

    def write(self, table: str, owner: str, content: str = "as written") -> str:
        assert self.up and self.volume, "the database is not there"
        key = (table, str(owner), str(uuid4()))
        self.rows[key] = content
        self.log.append((self.now, key, content))
        return key[2]

    def sql(self, query: str, *params: str) -> list[dict]:
        assert self.up, "the database is not there"
        self.sql_seen.append(query)
        self.pass_time(1)
        if "pg_stat_archiver" in query:
            stuck = self.defect == "archiver_stuck"
            return [{"wal": None if stuck else f"{1:08X}{0:08X}{len(self.segments) - 1:08X}"}]
        if "pg_walfile_name" in query:
            return [{"wal": f"{1:08X}{0:08X}{len(self.segments):08X}"}]
        table = re.search(r"FROM (\w+) r", query)[1]
        self.done.append("rows read")
        if table == "users" and params[0] in self.names and self.defect == "never_settles":
            self.rows["users", params[0], params[0]] = f"touched at {self.now}"
        return [{"id": row, "checksum": f"md5 {content}"} for (name, owner, row), content in self.rows.items()
                if name == table and owner == params[0]]

    # ------------------------------------------------------------------------------------------------ the harness

    async def make_user(self, _stack, *, display_name="E2E User"):
        user = e2e.TestUser(id=uuid4(), email=f"user-{uuid4().hex[:6]}@test.invalid", password="pw", access_token=f"at-{uuid4().hex}")
        self.rows["users", str(user.id), str(user.id)] = "as written"
        self.log.append((self.now, ("users", str(user.id), str(user.id)), "as written"))
        self.names[str(user.id)] = display_name
        self.write("audit_events", user.id)
        self.done.append("user")
        return user

    def provision_clinician(self, _stack, email, phone, *, on_call=True, assign=None):
        assert on_call is False, "a clinician who is on call would get the pages of other tests"
        return e2e.TestUser(id=uuid4(), email=email, password="pw", access_token="at-clinician", role="clinician")

    async def seed(self, _stack, user, *, crisis_text):
        assert crisis_text
        for table in ("memory_records", "crisis_alerts", "audit_events"):
            if self.defect != f"empty_{table}":
                self.write(table, user.id)
        return {"alert_id": str(uuid4()), "refused": []}

    async def sign_in(self, _stack, user):
        self.pass_time(1)
        self.rows["users", str(user.id), str(user.id)] = "after a login"       # last_login
        return {"access_token": f"again-{user.id}"}

    def audit_verify(self, _stack, *, expect_tip=None):
        if expect_tip is None:
            return {**TIP, "ok": self.defect != "audit_broken_before"}
        assert expect_tip == (5, "ab" * 32)
        return {**TIP, "ok": self.defect != "audit_tip_gone"}

    def wait_ready(self, _stack, service, timeout):
        self.pass_time(2000 if self.defect == "slow_start" else 5)
        self.done.append(f"ready {service}")
        if self.defect == "never_ready" and service == "therapy-service":
            raise TimeoutError(f"{service}: /ready is not 200")
        if self.defect == "unknown_error":
            raise RuntimeError(SECRET)

    def running_services(self, _stack):
        lost = {"alertmanager"} if self.defect == "alerts_stay_off" and self.restored_at is not None else set()
        return frozenset({*e2e.MVP_SERVICES, "postgres", "pg-backup", "alertmanager"} - lost)

    def docker(self, *args):
        if args[:2] == ("volume", "ls"):
            wanted = {f"label=com.docker.compose.project={PROJECT}", "label=com.docker.compose.volume=postgres_data"}
            assert wanted <= set(args)
            return "" if self.defect == "no_volume" else f"{PROJECT}_postgres_data\n"
        assert args == ("volume", "rm", f"{PROJECT}_postgres_data")
        assert "removed postgres" in self.done, "the volume is in use"
        self.volume, self.rows = False, {}
        self.done.append("volume")
        return ""

    # ------------------------------------------------------------------------------------------------ compose

    def compose(self, *args, check=True, timeout=None):
        out = ""
        match args:
            case ("run", "--rm", "-T", "backup", command):
                code, out = getattr(self, "_" + command.replace("-", "_"))()
                if check and code:
                    raise e2e.ComposeError(f"docker compose run exited {code}:\nno row is shown")
                return CompletedProcess(args, code, out, "")
            case ("kill", *services):
                assert set(services) == {"postgres", "pg-backup"}
                self.pass_time(1200 if self.defect == "slow_loss" else 1)
                self.up = False
            case ("stop",):
                self.pass_time(20)
                self.done.append("stopped")
            case ("rm", "-sf", *services):
                self.done += [f"removed {service}" for service in services]
            case ("up", "-d", *rest):
                assert self.restored_at is not None, "an up before the restore starts an empty database"
                assert "--build" not in rest
                self.up = True
                self.done.append("up postgres" if rest[-1] == "postgres" else "up")
                # as after the loss of a host: a container that is only started again can keep the state of the old one
                assert rest[-1] == "postgres" or "--force-recreate" in rest
                self.pass_time(10)
                if rest[-1] != "postgres":          # the services write again: no row stays as the restore made it
                    self.rows = {(table, owner, str(uuid4())): "written by a service" for table, owner, _ in self.rows}
            case _:
                raise AssertionError(args)
        return CompletedProcess(args, 0, out, "")

    def _status(self):
        target = "" if self.defect == "no_target" else f"backup_target={'s3' if self.defect == 's3' else 'local'}\n"
        good = self.backup is not None and self.defect != "no_backup_afterwards" and (self.restored_at is None or self.up)
        return (0 if good else 1), f"latest_backup_id=none\n{target}"

    def _backup_now(self):
        if self.defect == "backup_fails":
            return 1, ""
        self.pass_time(20)
        self.segments.append(self.now)
        self.backup = "20261225T090000Z"
        self.done.append("backup")
        return 0, f"backup_id={self.backup} completed_at={_iso(self.now)}\n"

    def _restore_latest(self):
        assert not self.volume and not self.up
        self.done.append("restore")
        if self.defect == "restore_fails":
            return 1, ""
        began, archived = self.now, self.segments[-1]
        if self.defect == "wal_is_not_replayed":
            archived = self.segments[1]             # the end of the base backup
        replayed = [entry for entry in self.log if entry[0] <= archived]
        for _, key, content in replayed:
            self.rows[key] = content
        kind, _, table = self.defect.partition(":")
        mine = [key for key in self.rows if key[0] == table and key[1] == next(iter(self.names))]
        if kind == "lost":
            del self.rows[mine[0]]
        if kind == "changed":
            self.rows[mine[0]] = "something else"
        markers = [key for _, key, _ in replayed if key[0] == "memory_records"][1:]
        last = max(entry[0] for entry in replayed)
        if self.defect.startswith("a_hole"):
            del self.rows[markers[1]]
        if self.defect == "a_hole_and_a_wrong_time":            # the restore says that it stopped before the hole
            last = self.segments[1]
        if self.defect == "the_end_is_missing":     # and recovered_to does not say so
            del self.rows[markers[-1]], self.rows[markers[-2]]
        self.now += 15_000 if self.defect == "slow_restore" else 30
        self.volume, self.restored_at = True, self.now
        return 0, f"restore_seconds={int(self.now - began)} backup_id={self.backup} recovered_to={_iso(last)}\n"

    # ------------------------------------------------------------------------------------------------ the routes

    async def edge(self, method, path, *, site="api", token=None, json=None):
        self.pass_time(1)
        if path.endswith("/acknowledge"):
            assert (method, token) == ("POST", "at-clinician")
            self.done.append("acknowledged")
            return httpx.Response(200, json={"status": "acknowledged"})
        assert (method, path, site) == ("GET", "/api/v1/users/me", "auth")
        user_id = token.removeprefix("again-")
        assert user_id in self.names, "an old session was used"
        name = SECRET if self.defect == "the_profile_does_not_decrypt" else self.names[user_id]
        return httpx.Response(200, json={"id": user_id, "display_name": name})

    def call(self, service, method, path, *, json=None, headers=None, timeout=None):
        assert (service, method, path) == ("memory-service", "POST", "/api/v1/memory/store")
        self.pass_time(1)
        row = self.write("memory_records", json["user_id"])
        self.pass_time(1)
        return SimpleNamespace(status=500 if self.defect == "store_refused" else 201, json={"record_id": row})


@pytest.fixture
def run(monkeypatch, tmp_path, capsys):
    """``run(defect)`` runs the drill on a world; returns the world, the exit code, the report and what was printed."""
    (tmp_path / e2e.RUN_MARKER).write_text("solace-e2e run dir\n", encoding="utf-8")
    (tmp_path / "e2e.env").write_text('ENVIRONMENT="production"\n', encoding="utf-8")

    def _run(defect=""):
        world, attached = _World(defect), []

        def attach(config):
            attached.append(config)
            return world

        for name, stand_in in {
                "attach_stack": attach, "make_user": world.make_user, "provision_clinician": world.provision_clinician,
                "seed_user_everywhere": world.seed, "sign_in": world.sign_in, "audit_verify": world.audit_verify,
                "wait_ready": world.wait_ready, "running_services": world.running_services, "_docker": world.docker,
                "time": SimpleNamespace(time=lambda: world.now, sleep=world.pass_time)}.items():
            monkeypatch.setattr(drill, name, stand_in)
        out = tmp_path / "deeper" / "drill.json"
        code = drill.main(["--project", PROJECT, "--env-file", str(tmp_path / "e2e.env"), "--compose-file",
                           str(REPO / "docker-compose.yml"), "--compose-file", str(REPO / "docker-compose.backup.yml"),
                           "--out", str(out)])
        world.attached = len(attached)
        return world, code, json.loads(out.read_text(encoding="utf-8")), capsys.readouterr()

    return _run


def test_a_database_that_comes_back_passes(run):
    world, code, report, printed = run()
    assert code == 0 and report["failed_step"] is None
    assert set(report["checks"]) == {"checksum_users", "checksum_memory_records", "checksum_audit_events", "checksum_crisis_alerts",
                                     "post_backup_rows", "profile_decrypts", "audit_chain", "backed_up_again", "all_running", "rpo_met",
                                     "rto_met"}
    assert all(value is True for value in report["checks"].values())
    # the last segment before the loss ended two minutes or more earlier: the loss is real, not a clean stop
    assert 120 <= report["rpo_seconds"] <= 330 and 30 < report["rto_seconds"] < 14400
    assert 0 < report["markers"]["recovered"] < report["markers"]["written"]
    assert report["backup_target"] == "local" and "D-25" in report["target_note"]
    assert json.loads(printed.out) == report                                    # the run directory goes at teardown


def test_the_steps_come_in_the_only_safe_order(run):
    world, *_ = run()
    steps = {"rows read", "backup", "volume", "restore", "up postgres", "up", "stopped"}
    order = [step for step, _ in groupby(step for step in world.done if step in steps)]
    # the restored rows are read while only postgres runs
    assert order == ["rows read", "backup", "stopped", "volume", "restore", "up postgres", "rows read", "up"]
    assert {step for step in world.done if step.startswith("ready")} == {f"ready {name}" for name in e2e.MVP_SERVICES}
    assert "acknowledged" in world.done                  # an open episode is paged again, and its row changes
    assert world.attached == 2                           # the ports are other ones after the start
    # the drill may not make its own loss smaller
    assert not [query for query in world.sql_seen if "pg_switch_wal" in query or "CHECKPOINT" in query.upper()]


@pytest.mark.parametrize(("defect", "failed"), [
    *((f"{kind}:{table}", {f"checksum_{table}"}) for kind in ("lost", "changed") for table in drill.TABLES),
    ("a_hole", {"post_backup_rows"}),
    ("a_hole_and_a_wrong_time", {"post_backup_rows"}),
    ("the_end_is_missing", {"post_backup_rows"}),
    ("wal_is_not_replayed", {"post_backup_rows"}),
    ("the_profile_does_not_decrypt", {"profile_decrypts"}),
    ("audit_tip_gone", {"audit_chain"}),
    ("no_backup_afterwards", {"backed_up_again"}),
    ("alerts_stay_off", {"all_running"}),               # no service is unready without it, and nobody would be told
    ("slow_loss", {"rpo_met"}),
    ("slow_restore", {"rto_met"}),
    ("slow_start", {"rto_met"}),
])
def test_each_loss_fails_its_own_check(run, defect, failed):
    _, code, report, printed = run(defect)
    assert code == 1 and report["failed_step"] is None
    got = {name for name, ok in report["checks"].items() if not ok}
    assert failed <= got <= failed | {"rpo_met"}         # a row that is missing at the end is also a longer loss
    assert SECRET not in printed.out + printed.err


@pytest.mark.parametrize(("defect", "step"), [
    ("empty_memory_records", "seed"), ("empty_crisis_alerts", "seed"), ("never_settles", "seed"), ("audit_broken_before", "seed"),
    ("no_target", "backup"), ("backup_fails", "backup"),
    ("store_refused", "write"), ("archiver_stuck", "write"),
])
def test_nothing_is_destroyed_before_the_drill_can_prove_something(run, defect, step):
    world, code, report, _ = run(defect)
    assert (code, report["failed_step"]) == (1, step)
    assert world.up and world.volume and not any(report["checks"].values())
    assert report["rpo_seconds"] is None and report["rto_seconds"] is None


@pytest.mark.parametrize(("defect", "step"), [("no_volume", "destroy"), ("restore_fails", "restore"), ("never_ready", "start")])
def test_a_drill_that_stops_half_way_has_failed(run, defect, step):
    world, code, report, printed = run(defect)
    assert (code, report["failed_step"]) == (1, step) and report["checks"]["rto_met"] is False
    assert report["rto_seconds"] is None and step in printed.err
    if step != "start":
        assert "up" not in world.done                    # never an empty database in place of the lost one


def test_an_error_of_a_library_is_named_by_its_type_only(run):
    _, code, report, printed = run("unknown_error")
    assert (code, report["failed_step"]) == (1, "start") and "start failed: RuntimeError\n" in printed.err
    assert SECRET not in printed.out + printed.err
    _, _, _, printed = run("never_ready")               # an error of the harness was written to be shown
    assert "TimeoutError: therapy-service: /ready is not 200" in printed.err


def test_a_drill_against_the_bucket_has_no_note(run):
    _, code, report, _ = run("s3")
    assert (code, report["backup_target"]) == (0, "s3") and "target_note" not in report


def test_the_log_of_the_steps_has_times_and_names_only(run):
    _, _, _, printed = run()
    lines = printed.err.splitlines()
    assert [line.split(" ", 1)[1] for line in lines] == ["seed", "backup", "write", "destroy", "restore", "start", "compare"]
    assert all(re.fullmatch(r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\dZ [a-z]+", line) for line in lines)


def test_a_docker_command_that_fails_says_why(monkeypatch):
    answers = [CompletedProcess([], 0, "a_volume\n", ""), CompletedProcess([], 1, "", "Error: volume is in use - [4711]\n")]
    monkeypatch.setattr(drill.subprocess, "run", lambda *args, **kwargs: answers.pop(0))
    assert drill._docker("volume", "ls", "-q") == "a_volume\n"
    with pytest.raises(drill.DrillError, match="docker volume rm exited 1: Error: volume is in use"):
        drill._docker("volume", "rm", "a_volume")
