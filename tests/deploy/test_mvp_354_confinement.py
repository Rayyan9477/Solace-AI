"""MVP-354: every strict container drops capabilities, forbids privilege escalation and has pids/CPU limits;
app containers run read-only; Caddy holds no NET_RAW."""
import os
import secrets
from pathlib import Path

import pytest

from deploy.env.registry import APP_SERVICES
from tests.deploy.conftest import DEV_SECRETS_FILE, PROFILES, ComposeProject, strict_env_file

BACKUP = "docker-compose.backup.yml"
OBSERVABILITY = "docker-compose.observability.yml"
# the services of the observability file: none keeps a capability (WS-04.13, WS-04.14)
MONITORS = {"alertmanager", "node-exporter", "docker-socket-proxy", "autoheal", "loki", "alloy"}
ALERT_MAIL = {"ALERTMANAGER_EMAIL_TO": "ops@solace.example.invalid", "ALERTMANAGER_SMTP_SMARTHOST": "relay.invalid:587"}
ROOT_CAPS = {"CHOWN", "DAC_OVERRIDE", "FOWNER", "SETGID", "SETUID"}
ALLOWED_CAPS = {"postgres": ROOT_CAPS, "redis": ROOT_CAPS, "pg-backup": ROOT_CAPS, "pg-restore": ROOT_CAPS, "backup": ROOT_CAPS,
                "caddy": {"NET_BIND_SERVICE"}, "weaviate": {"DAC_OVERRIDE"}}


@pytest.fixture
def strict(render):
    """Every service of the strict stack: both fragments, and the ones behind any profile (dev included)."""
    return render("strict", fragments=[OBSERVABILITY, BACKUP], profiles=["*"])


def _confined(name, svc):
    assert svc.get("cap_drop") == ["ALL"], name
    assert "no-new-privileges:true" in svc.get("security_opt", []), name
    assert int(svc.get("pids_limit") or 0) > 0, name   # -1 is unlimited
    # equal, not a subset: a service that loses a capability of its list does not start (caddy's binary cannot even be executed)
    assert set(svc.get("cap_add", [])) == ALLOWED_CAPS.get(name, set()), name


def test_every_strict_container_is_confined(strict):
    assert set(ALLOWED_CAPS) | MONITORS | {"mailhog", "kafka-ui"} <= set(strict.services)   # no profile hides one
    for name, svc in strict.services.items():
        _confined(name, svc)
        limits = svc.get("deploy", {}).get("resources", {}).get("limits", {})
        # Docker refuses a limit above the CPUs of the host, and the smallest instance of solace-staging.yaml has 2
        assert 0 < float(limits.get("cpus") or 0) <= 2, name
        assert limits.get("memory"), name


def test_dev_runs_with_the_same_confinement(render):
    r = render("dev", fragments=[OBSERVABILITY], profiles=["*"], overrides=ALERT_MAIL)
    assert {"mailhog", "kafka-ui", "weaviate"} | MONITORS <= set(r.services)
    for name, svc in r.services.items():
        _confined(name, svc)


def test_app_containers_are_read_only_and_autohealed(render):
    r = render("strict")
    for name in APP_SERVICES:
        svc = r.services[name]
        assert svc.get("read_only") is True and "/tmp" in " ".join(svc.get("tmpfs", [])), name  # noqa: S108 - a mount in the container
        assert svc["labels"]["solace.autoheal"] == "true", name


@pytest.mark.parametrize("profile", ["dev", "strict"])
def test_only_the_app_services_are_restarted_by_autoheal(render, profile):
    # a restarted postgres or a second run of migrate would do harm; their healthchecks are not /live
    fragments, settings = [OBSERVABILITY, BACKUP], {**ALERT_MAIL, "BACKUP_TARGET_DIR": "/srv/solace-backups"}
    if profile == "dev":
        fragments = [DEV_SECRETS_FILE, *fragments]
    labelled = {n for n, svc in render(profile, fragments=fragments, profiles=["*"], overrides=settings).services.items() if "solace.autoheal" in (svc.get("labels") or {})}
    assert labelled == set(APP_SERVICES)


@pytest.mark.parametrize("profile", ["dev", "strict"])
def test_only_who_needs_the_logs_shares_a_network_with_loki(render, profile):
    # it has no login: whoever reaches it reads 31 days of lines with user ids, and can stop it with one request
    services = render(profile, fragments=[OBSERVABILITY, *([BACKUP] if profile == "strict" else [])], profiles=["*"],
                      overrides=ALERT_MAIL if profile == "dev" else None).services
    assert {"caddy", "jaeger"} <= set(services)
    near = {n for n, svc in services.items() if set(svc.get("networks") or {}) & set(services["loki"]["networks"])}
    assert near == {"loki", "alloy", "grafana", "prometheus", "alertmanager"}
    # these two keep the networks of docker-compose.yml
    assert set(services["prometheus"]["networks"]) == {"monitoring", "backend", "data", "logs"}
    assert set(services["grafana"]["networks"]) == {"monitoring", "logs"}


@pytest.mark.parametrize("environment", ["staging", "production"])
def test_the_monitors_are_read_only_in_every_strict_environment(render, environment):
    services = render("strict", environment=environment, fragments=[OBSERVABILITY]).services
    assert {n for n in MONITORS if services[n].get("read_only") is not True} == set()


@pytest.mark.parametrize("environment", ["development", "test"])
def test_dev_alertmanager_is_not_read_only(render, environment):
    # its password is inline there, and compose refuses to start a read-only container with an inline config
    services = render("dev", environment=environment, fragments=[OBSERVABILITY], overrides=ALERT_MAIL).services
    assert [n for n in MONITORS if not services[n].get("read_only")] == ["alertmanager"]


@pytest.mark.parametrize("name", ["migrate", "caddy"])
def test_the_schema_job_and_the_edge_are_read_only_too(render, name):
    svc = render("strict").services[name]
    assert svc.get("read_only") is True and svc.get("tmpfs") == ["/tmp"]  # noqa: S108


def test_root_secret_readers_keep_dac_override(strict):
    """D-07: strict secret files are 0400 and owned by their non-root reader (WS-03.8), so a root wrapper that also
    reads one must keep DAC_OVERRIDE after cap_drop ALL, or the confined container cannot start."""
    from deploy.env.registry import ROOT_READERS_WITH_DAC_OVERRIDE
    assert ROOT_READERS_WITH_DAC_OVERRIDE <= set(strict.services)
    for name in sorted(ROOT_READERS_WITH_DAC_OVERRIDE):
        assert "DAC_OVERRIDE" in strict.services[name].get("cap_add", []), name


@pytest.mark.parametrize("profile,fragments", [("strict", (OBSERVABILITY, BACKUP)),
                                                ("dev", (DEV_SECRETS_FILE, OBSERVABILITY, BACKUP))])
def test_a_read_only_container_mounts_no_inline_config(render, profile, fragments):
    # compose copies an inline `content` into the container's root file system, so it refuses to start a read-only one
    # ("`file` is the sole supported option"), although `docker compose config` accepts it
    r = render(profile, fragments=fragments, profiles=("*",), overrides={"BACKUP_TARGET_DIR": "/srv/solace-backups", **ALERT_MAIL})
    read_only = {n: svc for n, svc in r.services.items() if svc.get("read_only")}
    assert {"pg-backup"} | MONITORS - ({"alertmanager"} if profile == "dev" else set()) <= set(read_only)
    for name, svc in read_only.items():
        for mount in svc.get("configs") or []:
            definition = r.config["configs"][mount["source"]]
            assert "content" not in definition and Path(definition["file"]).is_file(), (name, mount["source"])


def test_redis_keeps_its_generated_config_on_a_tmpfs(render):
    # The config holds the password. On the container's own disk it also outlives a restart, and with the kernel
    # setting fs.protected_regular (systemd's default) root cannot write the redis user's file in /tmp again.
    svc = render("strict").services["redis"]
    assert "/tmp/redis.conf" in svc["command"][-1] and svc.get("tmpfs") == ["/tmp"]  # noqa: S108


def test_strict_user_service_can_write_the_audit_metric(render):
    # CR-13: the nightly `audit_runtime verify --textfile /textfile/solace_audit.prom` runs in this container
    def textfile(r, name):
        return [v for v in r.services[name].get("volumes") or [] if v["target"] == "/textfile"]
    alone, with_backup = render("strict"), render("strict", fragments=[BACKUP])   # the backup file is not always loaded
    (mount,) = textfile(alone, "user-service")
    assert (mount["type"], mount["source"]) == ("volume", "solace_textfile_metrics") and not mount.get("read_only")
    assert "solace_textfile_metrics" in alone.config["volumes"]
    assert textfile(with_backup, "user-service")[0]["source"] == textfile(with_backup, "pg-backup")[0]["source"]
    assert [n for n in alone.services if textfile(alone, n)] == ["user-service"]


# --- real containers ----------------------------------------------------------------------------------------------


@pytest.mark.integration
@pytest.mark.e2e
def test_a_confined_strict_service_boots_and_writes_the_audit_metric(tmp_path):
    from deploy.env.registry import load_registry, secret_file_owner
    from deploy.key_ids import KEY_IDS_FILE
    from scripts.db import gen_certs
    (tmp_path / "backup-target").mkdir()
    strict_env_file(tmp_path / "strict.env")
    secrets_dir = tmp_path / "secrets"
    assert gen_certs.main(["--out", str(secrets_dir), "--san", "postgres"]) == 0
    if hasattr(os, "geteuid") and os.geteuid() == 0:   # as deploy.render_secrets leaves them on a strict host
        for path in (path for path in secrets_dir.iterdir() if path.suffix not in (".crt", ".key")):
            uid = 0 if path.name == KEY_IDS_FILE else secret_file_owner(load_registry(), path.name)
            os.chown(path, uid, uid)
            path.chmod(0o400)
    p = ComposeProject(f"solace-deploytest-{secrets.token_hex(4)}", tmp_path / "strict.env", files=PROFILES["strict"],
                       secrets_dir=secrets_dir)
    p.with_fragments([BACKUP], env={"BACKUP_TARGET_DIR": str(tmp_path / "backup-target")})
    try:
        # brings up postgres, migrate, redis, zookeeper and kafka as well, all confined and within their strict limits
        p.up(["user-service", "pg-backup"])
        ready = "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8001/ready', timeout=3)"
        assert p.poll("user-service", f'python -c "{ready}" 2>/dev/null')
        status = p.call("user-service", "sh", "-c", "cat /proc/1/status")
        assert "CapEff:\t0000000000000000" in status and "NoNewPrivs:\t1" in status
        assert "Read-only file system" in p.exec("user-service", "sh", "-c", "touch /home/appuser/probe")
        done = p._call(["exec", "-T", "user-service", "/app/docker/entrypoint.sh", "python", "-m",
                        "solace_security.audit_runtime", "verify", "--textfile", "/textfile/solace_audit.prom"], timeout=120)
        assert done.returncode == 0, done.stderr[-1000:]
        assert "solace_audit_chain_verify_ok 1.0" in p.textfile("solace_audit.prom")
    finally:
        p.down()
