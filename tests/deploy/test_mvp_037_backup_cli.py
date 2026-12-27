"""Backup CLI (WS-05 request 6): backup-now, restore-latest, status and age-metric run as
`docker compose run --rm backup <cmd>`, print ISO-8601 UTC timestamps, use fixed exit codes,
and the drill hook can only age the backup metric, never refresh it."""
import re
import time

import pytest

BACKUP = "docker-compose.backup.yml"
ISO = r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z"
CAPS = {"CHOWN", "DAC_OVERRIDE", "FOWNER", "SETGID", "SETUID"}


def _base_ts(p):
    return float(re.search(r'store="postgres_base"\}\s+(\d+(?:\.\d+)?)', p.textfile("solace_backup.prom")).group(1))


def test_backup_cli_is_on_demand_never_starts_postgres_and_is_confined(render):
    r = render("strict", fragments=[BACKUP], profiles=["ops"])
    svc = r.services["backup"]
    assert svc["entrypoint"] == ["solace-backup-cli"]
    assert not svc.get("depends_on") and not svc.get("ports")
    assert svc["cap_drop"] == ["ALL"] and set(svc.get("cap_add", [])) <= CAPS
    assert "no-new-privileges:true" in svc["security_opt"] and svc["deploy"]["resources"]["limits"]["cpus"]
    assert svc["deploy"] == r.services["pg-backup"]["deploy"]
    # solace/pg-backup is no name to ask a registry for. Built, like pg-restore: without SOLACE_IMAGE_TAG in the shell the tag
    # is dev, and an image of that name can be months old (WS-03.F7)
    agent = r.services["pg-backup"]
    assert (svc["build"], svc["pull_policy"], svc["image"]) == (agent["build"], "build", agent["image"])
    assert "backup" not in render("strict", fragments=[BACKUP]).services


@pytest.mark.integration
@pytest.mark.e2e
def test_backup_now_status_and_restore_latest(generated_project, tmp_path):
    target = tmp_path / "t"
    target.mkdir()
    p = generated_project.with_fragments([BACKUP], env={"BACKUP_TARGET_DIR": str(target)})
    p.up(["postgres", "pg-backup"])
    p.execute("CREATE TABLE cli_drill(id int primary key)")
    p.execute("INSERT INTO cli_drill SELECT generate_series(1, 50)")
    now = p.run("backup", "backup-now")
    assert now.returncode == 0 and re.search(rf"^backup_id=\S+ completed_at={ISO}$", now.stdout, re.M)
    seg = p.psql("SELECT pg_walfile_name(pg_switch_wal()) AS f")[0][0]
    deadline = time.monotonic() + 120
    while not (target / "wal" / f"{seg}.gpg").exists():
        assert time.monotonic() < deadline, "WAL segment never reached the backup target"
        time.sleep(2)
    deadline = time.monotonic() + 60  # the postgres_wal stamp follows the push in the same agent cycle
    while (st := p.run("backup", "status", check=False)).returncode != 0:
        assert time.monotonic() < deadline, st.stdout
        time.sleep(3)
    assert re.search(rf"^postgres_base_last_success={ISO}$", st.stdout, re.M)
    assert re.search(rf"^postgres_wal_last_success={ISO}$", st.stdout, re.M)
    assert re.search(r"^latest_backup_id=" + re.search(r"backup_id=(\S+)", now.stdout)[1] + "$", st.stdout, re.M)
    assert re.search(r"^backup_target=local$", st.stdout, re.M)  # no BACKUP_S3_URI: the drill must say so (D-25)
    assert p.run("backup", "restore-latest", check=False).returncode == 2  # postgres still running
    p.destroy_volume("postgres", "postgres_data")
    res = p.run("backup", "restore-latest")
    assert res.returncode == 0 and re.search(rf"recovered_to={ISO}", res.stdout)
    # the stamps are still fresh, but the newest base backup is from before the restore
    stale = p.run("backup", "status", check=False)
    assert stale.returncode == 1 and "timeline" in stale.stderr, stale.stdout + stale.stderr
    p.up(["postgres"])
    assert p.psql("SELECT count(*) FROM cli_drill") == [(50,)]
    deadline = time.monotonic() + 180
    while (st := p.run("backup", "status", check=False)).returncode != 0:
        assert time.monotonic() < deadline, st.stdout + st.stderr
        time.sleep(3)
    assert re.search(r"^latest_backup_id=(\S+)$", st.stdout, re.M)[1] > re.search(r"backup_id=(\S+)", now.stdout)[1]


@pytest.mark.integration
@pytest.mark.e2e
def test_age_metric_only_makes_the_metric_older(generated_project, tmp_path):
    target = tmp_path / "t"
    target.mkdir()
    p = generated_project.with_fragments([BACKUP], env={"BACKUP_TARGET_DIR": str(target)})
    p.up(["postgres", "pg-backup"])
    assert p.run("backup", "backup-now").returncode == 0
    p.stop("pg-backup")
    assert p.run("backup", "age-metric", "100000").returncode == 0
    aged = _base_ts(p)
    assert time.time() - aged >= 100000
    assert p.run("backup", "age-metric", "10").returncode == 0
    assert _base_ts(p) == aged
    assert p.run("backup", "status", check=False).returncode == 1
    assert p.run("backup", "age-metric", "soon", check=False).returncode == 64
