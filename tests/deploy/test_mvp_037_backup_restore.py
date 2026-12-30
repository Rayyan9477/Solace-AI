"""MVP-037: Postgres is backed up continuously and encrypted off the data volume; a destroyed volume is restored
to the last archived transaction within the RTO, and the backup holds no plaintext."""
import json
import re
import secrets
import threading
import time
from string import Template

import pytest
import yaml
from cryptography import x509

from deploy.env.compose_render import ComposeRenderError
from scripts.db.images import POSTGRES_IMAGE
from tests.deploy.conftest import PROFILES, REPO, ComposeProject, strict_env_file

BACKUP = "docker-compose.backup.yml"
ARCHIVE_COMMAND = ("archive_command=if [ -e /wal-spool/.enabled ] || { [ -e /wal-spool/.tail ] && [ ! -e /wal-spool/%f ]"
                   " && ls /wal-spool | awk 'END { getline limit < \"/wal-spool/.tail\"; exit limit + 0 && NR >= limit + 0 }'; }; then test ! -f /wal-spool/%f && cp %p /wal-spool/%f.part"
                   " && sync /wal-spool/%f.part && mv /wal-spool/%f.part /wal-spool/%f; fi")
CAPS = {"CHOWN", "DAC_OVERRIDE", "FOWNER", "SETGID", "SETUID"}
SHA = "SELECT md5(string_agg(id::text || body, ',' ORDER BY id)) FROM backup_drill"


def _volumes(service):
    return {v["target"]: v for v in service["volumes"]}


# --- compose ------------------------------------------------------------------------------------------------------


def test_fragment_adds_backup_services_without_redefining_base(render):
    r = render("strict", fragments=[BACKUP])
    assert "pg-backup" in r.services and not r.services["pg-backup"].get("ports")
    assert "pg-restore" not in r.services
    frag = yaml.safe_load((REPO / BACKUP).read_text(encoding="utf-8"))
    assert not set(frag["services"]) & set(render("strict").services)
    mounted = set(r.secret_mounts("pg-backup"))
    assert mounted == {"BACKUP_ENCRYPTION_KEY", "POSTGRES_SUPERUSER_PASSWORD", "postgres-ca.crt"}
    env = r.container_env("pg-backup")
    assert (env["ENVIRONMENT"], env["BACKUP_BASE_INTERVAL_SECONDS"], env["BACKUP_WAL_PUSH_SECONDS"], env["BACKUP_RETENTION_DAYS"],
            env["BACKUP_S3_URI"], env["BACKUP_KMS_KEY_ID"]) == ("production", "86400", "30", "35", "", "")


def test_restore_is_on_demand_and_gets_only_the_backup_key(render):
    r = render("strict", fragments=[BACKUP], profiles=["restore"])
    assert set(r.secret_mounts("pg-restore")) == {"BACKUP_ENCRYPTION_KEY"}
    assert r.services["pg-restore"]["entrypoint"] == ["solace-restore"]
    assert not r.services["pg-restore"].get("depends_on") and not r.services["pg-restore"].get("ports")
    assert _volumes(r.services["pg-restore"])["/backup-target"]["read_only"] is True


def test_every_restore_sees_the_wal_that_still_waits_in_the_spool(render):
    services = render("strict", fragments=[BACKUP], profiles=["restore", "ops"]).services
    for name in ("pg-restore", "backup"):         # restore-latest runs in `backup`
        spool = _volumes(services[name])["/wal-spool"]
        assert spool["source"] == "pg_wal_spool" and spool["read_only"] is True, name


@pytest.mark.parametrize("profile", ["dev", "strict"])
def test_postgres_archives_wal_only_through_the_spool(render, profile):
    postgres = render(profile).services["postgres"]
    assert {"archive_mode=on", "archive_timeout=300", ARCHIVE_COMMAND} <= set(postgres["command"])
    assert _volumes(postgres)["/wal-spool"]["source"] == "pg_wal_spool"    # in the base file: no `up` can drop it


def test_the_agent_can_ship_what_a_restore_kept(render):
    spool = _volumes(render("strict", fragments=[BACKUP]).services["pg-backup"])["/wal-restore"]
    assert spool["source"] == "pg_wal_restore" and not spool.get("read_only")


def test_the_backup_containers_are_confined(render):
    services = render("strict", fragments=[BACKUP], profiles=["restore"]).services
    for name in ("pg-backup", "pg-restore"):
        svc = services[name]
        assert svc["cap_drop"] == ["ALL"] and set(svc["cap_add"]) <= CAPS, name
        assert svc["security_opt"] == ["no-new-privileges:true"] and svc["read_only"] is True, name
        assert svc["deploy"]["resources"]["limits"]["cpus"] and svc["deploy"]["resources"]["limits"]["memory"], name
        assert list(svc["networks"]) == ["data"], name
    # least access to PHI: the agent reads what it needs over SQL
    assert "/var/lib/postgresql/data" not in _volumes(services["pg-backup"])


def test_a_missing_target_directory_is_never_created(render):
    # docker would make an absent bind source on the root disk, for example when the backup volume is not mounted
    services = render("strict", fragments=[BACKUP], profiles=["restore", "ops"]).services
    for name in ("pg-backup", "pg-restore", "backup"):
        mount = _volumes(services[name])["/backup-target"]
        assert mount["type"] == "bind" and not (mount.get("bind") or {}).get("create_host_path"), name
    with pytest.raises(ComposeRenderError, match="BACKUP_TARGET_DIR must be set"):
        render("dev", fragments=[BACKUP], overrides={"SOLACE_SECRETS_DIR": "/nowhere"}, drop=["BACKUP_TARGET_DIR"])


def test_the_image_is_the_base_services_postgres(render):
    dockerfile = (REPO / "deploy/backup/Dockerfile").read_text(encoding="utf-8")
    args = dict(re.findall(r"^ARG (\w+)=(\S+)$", dockerfile, re.M))   # the base is a build argument with a default
    bases = [Template(ref).substitute(args) for ref in re.findall(r"^FROM (\S+)", dockerfile, re.M)]
    gosu, *rest = bases   # WS-01.F6: the first stage only builds gosu
    assert gosu.startswith("golang:") and rest == [render("strict").services["postgres"]["image"]]
    r = render("strict", fragments=[BACKUP], profiles=["restore", "ops"])
    assert {r.services[n]["image"] for n in ("pg-backup", "pg-restore", "backup")} == {"solace/pg-backup:dev"}


# --- real containers ----------------------------------------------------------------------------------------------


def _last_line(proc):
    """The command's own output: `run --build` puts the build log before it."""
    return proc.stdout.strip().splitlines()[-1]


def _wait_for_wal(p, target):
    """Finish the current WAL segment and wait until it is on the target."""
    segment = p.psql("SELECT pg_walfile_name(pg_switch_wal()) AS f")[0][0]
    deadline = time.monotonic() + 120
    while not (target / "wal" / f"{segment}.gpg").exists():
        assert time.monotonic() < deadline, "WAL segment never reached the backup target"
        time.sleep(2)
    return segment


def _change_target(p, target, *command):
    """Move or remove a file of the agent in a container: it belongs to root, and on a CI runner this process is not root."""
    p._docker_run(command[0], ["run", "--rm", "--network", "none", "--entrypoint", command[0], "-v", f"{target}:/backup-target",
                               POSTGRES_IMAGE, *command[1:]])


def _manifests(target):
    return {f.parent.name: json.loads(f.read_text(encoding="utf-8")) for f in (target / "base").glob("*/manifest.json")}


@pytest.fixture
def backed_up(generated_project, tmp_path):
    target = tmp_path / "backup-target"
    target.mkdir()
    p = generated_project.with_fragments([BACKUP], env={"BACKUP_TARGET_DIR": str(target)})
    p.up(["postgres", "pg-backup"])
    return p, target


@pytest.mark.integration
@pytest.mark.e2e
def test_restore_drill_recovers_every_archived_row(backed_up):
    p, target = backed_up
    p.execute("CREATE TABLE backup_drill(id int primary key, body text)")
    p.execute("INSERT INTO backup_drill SELECT g, md5(g::text) FROM generate_series(1, 1000) g")
    backup_id = p.call("pg-backup", "solace-backup", "base-now").strip()
    assert re.fullmatch(r"\d{8}T\d{6}Z", backup_id)
    p.execute("INSERT INTO backup_drill SELECT g, md5(g::text) FROM generate_series(1001, 1100) g")
    _wait_for_wal(p, target)
    checksum = p.psql(SHA)
    # the runtime secrets never show in a process list or the log
    shown = p._call(["logs", "pg-backup"]).stdout + p.inspect_env("pg-backup")
    assert [n for n in ("BACKUP_ENCRYPTION_KEY", "POSTGRES_SUPERUSER_PASSWORD") if p.secret(n) in shown] == []
    p.destroy_volume("postgres", "postgres_data")
    started = time.monotonic()
    out = _last_line(p.run("pg-restore", profiles=["restore"]))
    elapsed = time.monotonic() - started
    print(f"drill: {out} wall_seconds={elapsed:.1f}")
    assert re.fullmatch(rf"restore_seconds=\d+ backup_id={backup_id} recovered_to=\d{{4}}-\d\d-\d\dT\d\d:\d\d:\d\dZ", out)
    assert elapsed < 900
    p.up(["postgres"])
    assert p.psql("SELECT count(*) FROM backup_drill") == [(1100,)]
    assert p.psql(SHA) == checksum
    assert p.psql("SELECT pg_is_in_recovery() AS r, current_setting('restore_command') AS c") == [(False, "")]
    p.stop("pg-backup")       # it may be in the middle of the base backup of the new timeline
    files = [f for f in target.rglob("*") if f.is_file()]
    assert {f.suffix for f in files} == {".gpg", ".json"}
    for f in files:
        assert b"backup_drill" not in f.read_bytes()
    assert p.textfile("solace_backup.prom").count("solace_backup_last_success_timestamp_seconds") == 2
    # neither the restore nor the agent leaves plaintext in its working volume
    left = p._docker_run("listing", ["run", "--rm", "--network", "none", "--entrypoint", "ls", "-v", f"{p.name}_pg_wal_restore:/r",
                                     "-v", f"{p.name}_pg_backup_work:/w", POSTGRES_IMAGE, "-A", "/r", "/w"]).stdout
    assert left.split() == ["/r:", "/w:"]


@pytest.mark.integration
@pytest.mark.e2e
def test_a_second_disaster_after_a_restore_loses_nothing(backed_up):
    # after a restore the cluster is on a new timeline: without a fresh base and the timeline's history file on the
    # target, a second restore would silently stop where the first one did
    p, target = backed_up
    p.execute("CREATE TABLE backup_drill(id int primary key, body text)")
    p.execute("INSERT INTO backup_drill VALUES (1, 'before')")
    _wait_for_wal(p, target)
    first = min(_manifests(target))
    p.destroy_volume("postgres", "postgres_data")
    p.run("pg-restore", profiles=["restore"])
    p.up(["postgres", "pg-backup"])
    deadline = time.monotonic() + 120
    while not any(m["timeline"] == 2 for m in _manifests(target).values()):
        assert time.monotonic() < deadline, "no base backup of the new timeline"
        time.sleep(2)
    assert (target / "wal/00000002.history.gpg").is_file()
    p.execute("INSERT INTO backup_drill VALUES (2, 'between')")
    segment = _wait_for_wal(p, target)
    assert segment.startswith("00000002")
    # the newest base, then the oldest one across the timeline switches: both reach the last row, each on a new timeline
    for args, timeline in ((), 3), (("--backup-id", first), 4):
        p.destroy_volume("postgres", "postgres_data")
        p.run("pg-restore", *args, profiles=["restore"])
        p.up(["postgres"])
        assert p.psql("SELECT id FROM backup_drill ORDER BY id") == [(1,), (2,)], args
        assert p.psql("SELECT timeline_id AS t FROM pg_control_checkpoint()") == [(timeline,)], args
        history = target / f"wal/{timeline:08X}.history.gpg"
        deadline = time.monotonic() + 120
        while not history.exists():
            assert time.monotonic() < deadline, "the history file of the new timeline never reached the target"
            time.sleep(2)


def _now(p):
    """The database's time as a target time; the changes before and after it are at least a second away."""
    time.sleep(2)
    moment = p.psql("SELECT to_char(now() AT TIME ZONE 'UTC', 'YYYY-MM-DD\"T\"HH24:MI:SS\"Z\"') AS t")[0][0]
    time.sleep(2)
    return moment


# A base backup that passes every check and then cannot be recovered: it lacks the WAL that makes it consistent, and its
# manifest does not say so.
BROKEN_BASE = """set -e; cd /backup-target/base; mkdir -m 0700 /tmp/g; echo x > /tmp/x; cp -r {id} 20200101T000000Z; cd 20200101T000000Z
tar -C /tmp -czf /tmp/x.tar.gz x; rm pg_wal.tar.gz.gpg
gpg --homedir /tmp/g --batch --quiet --no-autostart --pinentry-mode loopback --s2k-count 65536 \\
    --passphrase-file /run/secrets/BACKUP_ENCRYPTION_KEY --symmetric --output pg_wal.tar.gz.gpg /tmp/x.tar.gz
sed -i 's/{id}/20200101T000000Z/; s/"start_wal_segment": .*/"start_wal_segment": "{last}"/' manifest.json"""


@pytest.mark.integration
@pytest.mark.e2e
def test_restore_to_a_point_in_time_and_its_refusals(backed_up):
    p, target = backed_up
    p.execute("CREATE TABLE backup_drill(id int primary key, body text)")
    p.execute("INSERT INTO backup_drill VALUES (1, 'kept')")
    moment = _now(p)
    p.execute("DELETE FROM backup_drill")      # the mistake
    last = _wait_for_wal(p, target)
    refused = p.run("pg-restore", "--wipe", profiles=["restore"], check=False)
    assert refused.returncode == 2 and "stop postgres first" in refused.stderr
    p.call("pg-backup", "sh", "-c", BROKEN_BASE.format(id=min(_manifests(target)), last=last))
    p.stop("pg-backup")
    # from here on nothing is shipped: the services that stop after the agent still write
    p.execute("INSERT INTO backup_drill VALUES (2, 'only on the volume')")
    late_moment = _now(p)
    p.execute("DELETE FROM backup_drill")
    p.stop("postgres")
    refused = p.run("pg-restore", profiles=["restore"], check=False)
    assert refused.returncode == 1 and "--wipe" in refused.stderr    # never over an existing database unasked
    late = p.run("pg-restore", "--wipe", "--target-time", "2099-01-01T00:00:00Z", profiles=["restore"], check=False)
    assert late.returncode == 1 and "last archived" in late.stderr and "Nothing was changed" in late.stderr
    p.up(["postgres"])                         # it says so before it deletes anything
    assert p.psql("SELECT count(*) FROM backup_drill") == [(0,)]
    p.stop("postgres")
    failed = p.run("pg-restore", "--wipe", "--backup-id", "20200101T000000Z", profiles=["restore"], check=False)
    assert failed.returncode == 1 and "the recovery failed" in failed.stderr, failed.stderr
    # the failed restore left a data directory that Postgres does not start on by mistake
    started = p.run("postgres", check=False, timeout=90)
    assert started.returncode != 0 and "restore_command" in started.stdout + started.stderr
    # and the last WAL of the deleted database is still there for the next try
    out = _last_line(p.run("pg-restore", "--wipe", "--target-time", late_moment, profiles=["restore"]))
    assert moment < re.search(r"recovered_to=(\S+Z)$", out)[1] <= late_moment
    p.up(["postgres"])
    assert p.psql("SELECT body FROM backup_drill") == [("only on the volume",)]
    p.stop("postgres")
    # that restore began timeline 2, and no agent has seen it: which one to follow is the operator's choice
    refused = p.run("pg-restore", "--wipe", "--target-time", moment, profiles=["restore"], check=False)
    assert refused.returncode == 1 and "--timeline 1" in refused.stderr
    out = _last_line(p.run("pg-restore", "--wipe", "--target-time", moment, "--timeline", "1", profiles=["restore"]))
    assert re.search(r"recovered_to=(\S+Z)$", out)[1] <= moment
    p.up(["postgres"])
    assert p.psql("SELECT body FROM backup_drill") == [("kept",)]
    assert p.psql("SELECT timeline_id AS t FROM pg_control_checkpoint()") == [(3,)]     # 2 was taken


@pytest.mark.integration
@pytest.mark.e2e
def test_a_restore_that_went_back_too_far_can_be_repeated(backed_up):
    # the host lost its power, so the last changes are only in the old data directory, and the first target time was too early
    p, target = backed_up
    p.execute("CREATE TABLE backup_drill(id int primary key, body text)")
    p.execute("INSERT INTO backup_drill VALUES (1, 'archived')")
    archived = _wait_for_wal(p, target)
    moments = []
    for row in (2, 3, 4):
        p.execute(f"INSERT INTO backup_drill VALUES ({row}, 'only on the volume')")  # noqa: S608
        moments.append(_now(p))
    p._check("docker compose kill", p._call(["kill"], timeout=120))
    first = p.run("pg-restore", "--wipe", "--target-time", moments[0], profiles=["restore"])
    assert "are kept" in first.stderr
    p.up(["postgres", "pg-backup"])
    assert p.psql("SELECT id FROM backup_drill ORDER BY id") == [(1,), (2,)]
    # the agent brings it to the target, encrypted, and leaves no plaintext behind
    assert p.poll("pg-backup", 'test -z "$(ls -A /wal-restore)"'), p._call(["logs", "pg-backup"]).stdout
    late = [f.name for f in (target / "wal").glob("00000001*") if f.name[:24] > archived and len(f.name) == 28]
    assert late and (target / "wal/00000002.history.gpg").is_file()
    p._check("docker compose stop", p._call(["stop"], timeout=300))
    # without one of them the older timeline is known to be incomplete
    _change_target(p, target, "mv", f"/backup-target/wal/{late[0]}", "/backup-target/aside")
    refused = p.run("pg-restore", "--wipe", "--timeline", "1", profiles=["restore"], check=False)
    assert refused.returncode == 1 and late[0][:24] in refused.stderr and "Nothing was changed" in refused.stderr
    _change_target(p, target, "mv", "/backup-target/aside", f"/backup-target/wal/{late[0]}")
    for args, rows in (["--target-time", moments[1]], [(1,), (2,), (3,)]), ([], [(1,), (2,), (3,), (4,)]):
        p.run("pg-restore", "--wipe", "--timeline", "1", *args, profiles=["restore"])
        p.up(["postgres"])
        assert p.psql("SELECT id FROM backup_drill ORDER BY id") == rows
        p.stop("postgres")


@pytest.mark.integration
@pytest.mark.e2e
def test_a_full_restore_after_a_crash_leaves_every_moment_in_reach(backed_up):
    # it replays the WAL that only the old data directory had; the mistake is found in the restored data, before any agent ran
    p, target = backed_up
    p.execute("CREATE TABLE backup_drill(id int primary key, body text)")
    p.execute("INSERT INTO backup_drill VALUES (1, 'archived')")
    _wait_for_wal(p, target)
    p.execute("INSERT INTO backup_drill VALUES (2, 'only on the volume')")
    moment = _now(p)
    p.execute("INSERT INTO backup_drill VALUES (3, 'the mistake')")
    p._check("docker compose kill", p._call(["kill"], timeout=120))
    for args, rows in ([], [(1,), (2,), (3,)]), (["--timeline", "1", "--target-time", moment], [(1,), (2,)]):
        assert "are kept" in p.run("pg-restore", "--wipe", *args, profiles=["restore"]).stderr
        p.up(["postgres"])
        assert p.psql("SELECT id FROM backup_drill ORDER BY id") == rows
        p.stop("postgres")
    p.up(["postgres", "pg-backup"])
    assert p.poll("pg-backup", 'test -z "$(ls -A /wal-restore)"'), p._call(["logs", "pg-backup"]).stdout


@pytest.mark.integration
@pytest.mark.e2e
def test_a_base_that_ran_when_the_timeline_ended_is_not_used_again(backed_up):
    p, target = backed_up
    p.execute("CREATE TABLE backup_drill(id int primary key, body text)")
    _wait_for_wal(p, target)
    first = max(_manifests(target))
    # hold the next base backup in the middle of the data; as postgres, because root has no CAP_KILL there
    p.execute("CREATE TABLE filler AS SELECT g, md5(random()::text) || md5(random()::text) AS body FROM generate_series(1, 1000000) g")
    hold = ("until pid=$(psql -X -At -U postgres -c \"SELECT pid FROM pg_stat_progress_basebackup WHERE phase = 'streaming database files'\")"
            " && [ -n \"$pid\" ]; do :; done; kill -STOP $pid; echo $pid")
    walsender = []
    held = threading.Thread(target=lambda: walsender.append(p._call(["exec", "-T", "-u", "postgres", "postgres", "sh", "-c", hold], timeout=120).stdout.strip()))
    held.start()
    base = threading.Thread(target=lambda: p.call("pg-backup", "solace-backup", "base-now"))
    base.start()
    held.join()
    p.execute("INSERT INTO backup_drill VALUES (1, 'kept')")
    moment = _now(p)
    p.execute("INSERT INTO backup_drill VALUES (2, 'the mistake')")
    assert max(_manifests(target)) == first
    p._check("kill -CONT", p._call(["exec", "-T", "-u", "postgres", "postgres", "kill", "-CONT", walsender[0]], timeout=60))
    base.join()
    second = max(_manifests(target))
    assert second > first
    _wait_for_wal(p, target)
    p._check("docker compose stop", p._call(["stop"], timeout=300))
    out = _last_line(p.run("pg-restore", "--wipe", "--target-time", moment, profiles=["restore"]))
    assert f"backup_id={first} " in out
    # the second loss comes before the new timeline has a base backup
    again = p.run("pg-restore", "--wipe", "--timeline", "2", profiles=["restore"])
    assert f"backup_id={first} " in _last_line(again) and f"{second} is not on the way to timeline 2" in again.stderr
    p.up(["postgres"])
    assert p.psql("SELECT id FROM backup_drill") == [(1,)]


@pytest.mark.integration
@pytest.mark.e2e
def test_a_stop_of_the_stack_loses_no_change(backed_up):
    p, target = backed_up
    p.execute("CREATE TABLE backup_drill(id int primary key, body text)")
    _wait_for_wal(p, target)
    p.execute("INSERT INTO backup_drill VALUES (1, 'a moment before the stop')")
    p._check("docker compose stop", p._call(["stop"], timeout=300))
    # the agent stopped first and shipped the open segment, so the row survives the volume ...
    p.destroy_volume("postgres", "postgres_data")
    p.run("pg-restore", profiles=["restore"])
    p.up(["postgres", "pg-backup"])
    assert p.psql("SELECT id FROM backup_drill") == [(1,)]
    deadline = time.monotonic() + 120
    while not any(m["timeline"] == 2 for m in _manifests(target).values()):
        assert time.monotonic() < deadline, "no base backup of the new timeline"
        time.sleep(2)
    # ... and what is written after the agent has gone survives the documented restore on the same host, also when it is
    # in a finished segment: Postgres removes that from pg_wal as soon as archive_command says that it is archived
    p.stop("pg-backup")
    p.execute("INSERT INTO backup_drill VALUES (2, 'after the agent')")
    p.psql("SELECT pg_walfile_name(pg_switch_wal()) AS f")
    p.execute("INSERT INTO backup_drill VALUES (3, 'just before the end')")
    p._check("docker compose stop", p._call(["stop"], timeout=300))
    p.run("pg-restore", "--wipe", profiles=["restore"])
    p.up(["postgres"])
    assert p.psql("SELECT id FROM backup_drill ORDER BY id") == [(1,), (2,), (3,)]


@pytest.mark.integration
@pytest.mark.e2e
def test_wal_that_waits_for_a_dead_agent_is_restored(backed_up):
    p, target = backed_up
    p.execute("CREATE TABLE backup_drill(id int primary key, body text)")
    _wait_for_wal(p, target)
    p._check("docker compose kill", p._call(["kill", "pg-backup"], timeout=120))
    for row in (1, 2):
        p.execute(f"INSERT INTO backup_drill VALUES ({row}, 'waiting')")
        waiting = p.psql("SELECT pg_walfile_name(pg_switch_wal()) AS f")[0][0]
    deadline = time.monotonic() + 60
    while p.psql("SELECT last_archived_wal AS w FROM pg_stat_archiver") != [(waiting,)]:
        assert time.monotonic() < deadline, "Postgres did not archive into the spool"
        time.sleep(1)
    assert not (target / f"wal/{waiting}.gpg").exists()
    p.destroy_volume("postgres", "postgres_data")
    p.run("backup", "restore-latest")
    p.up(["postgres"])
    assert p.psql("SELECT id FROM backup_drill ORDER BY id") == [(1,), (2,)]


@pytest.mark.integration
@pytest.mark.e2e
def test_a_hole_in_the_wal_stops_the_restore_with_nothing_changed(backed_up):
    p, target = backed_up
    p.execute("CREATE TABLE backup_drill(id int primary key, body text)")
    segments = []
    for row in (1, 2, 3):
        p.execute(f"INSERT INTO backup_drill VALUES ({row}, 'x')")
        segments.append(_wait_for_wal(p, target))
    _change_target(p, target, "rm", f"/backup-target/wal/{segments[1]}.gpg")
    p._check("docker compose kill", p._call(["kill", "pg-backup"], timeout=120))
    p.destroy_volume("postgres", "postgres_data")
    refused = p.run("backup", "restore-latest", check=False)
    assert refused.returncode == 1 and segments[1] in refused.stderr and "Nothing was changed" in refused.stderr
    p.run("pg-restore", "--accept-loss", profiles=["restore"])
    p.up(["postgres"])
    assert p.psql("SELECT id FROM backup_drill") == [(1,)]


@pytest.mark.integration
@pytest.mark.e2e
def test_strict_replicates_over_verified_tls_only(tmp_path):
    from scripts.db import gen_certs
    target = tmp_path / "backup-target"
    target.mkdir()
    env_file = tmp_path / "strict.env"
    secrets_dir = tmp_path / "secrets"
    values = strict_env_file(env_file)
    assert gen_certs.main(["--out", str(secrets_dir), "--san", "postgres"]) == 0
    p = ComposeProject(f"solace-deploytest-{secrets.token_hex(4)}", env_file, files=PROFILES["strict"], secrets_dir=secrets_dir)
    p.with_fragments([BACKUP], env={"BACKUP_TARGET_DIR": str(target)})
    try:
        p.up(["postgres", "pg-backup"])
        p.execute("CREATE TABLE backup_drill(id int primary key, body text); INSERT INTO backup_drill VALUES (1, 'strict')")
        p.call("pg-backup", "solace-backup", "base-now")
        _wait_for_wal(p, target)
        # WS-04.F6: when the CA and the certificate that the server really uses end, read with the tools of the image
        shown = p.textfile("solace_certificates.prom")
        for file in ("postgres-ca.crt", "server.crt"):
            end = x509.load_pem_x509_certificate((secrets_dir / file).read_bytes()).not_valid_after_utc
            assert f'solace_certificate_expiry_timestamp_seconds{{file="{file}"}} {int(end.timestamp())}\n' in shown, shown
        # the server refuses a plaintext replication login, and the client a server whose certificate it cannot verify
        login = ("umask 077; printf 'postgres:5432:*:postgres:%s\\n' \"$(cat /run/secrets/POSTGRES_SUPERUSER_PASSWORD)\" > /tmp/p; "
                 "PGPASSFILE=/tmp/p psql -X -w -h {} 'sslmode={} replication=true dbname=postgres user=postgres' -c IDENTIFY_SYSTEM; rm /tmp/p")
        plain = p.exec("pg-backup", "sh", "-c", login.format("postgres", "disable"))
        assert "no encryption" in plain or "rejects" in plain, plain
        address = p.exec("postgres", "hostname", "-i").strip()
        unnamed = p.exec("pg-backup", "sh", "-c", login.format(address, "verify-full sslrootcert=/run/secrets/postgres-ca.crt"))
        assert "does not match host name" in unnamed, unnamed
        shown = p._call(["logs", "pg-backup"]).stdout
        assert values["BACKUP_ENCRYPTION_KEY"] not in shown and values["POSTGRES_SUPERUSER_PASSWORD"] not in shown
        # the monthly drill of the runbook: a second project restores the same target beside the running stack
        drill = ComposeProject(f"{p.name}-drill", env_file, files=p.files, secrets_dir=secrets_dir)
        try:
            drill.run("pg-restore", profiles=["restore"])
            drill.up(["postgres"])
            assert drill.psql("SELECT body FROM backup_drill") == p.psql("SELECT body FROM backup_drill") == [("strict",)]
        finally:
            drill.down()
        p.destroy_volume("postgres", "postgres_data")
        p.run("pg-restore", profiles=["restore"])
        p.up(["postgres"])
        assert p.psql("SELECT body FROM backup_drill") == [("strict",)]
    finally:
        p.down()
