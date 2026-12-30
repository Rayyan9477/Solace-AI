# tests/bootstrap/test_mvp_044_host_backup_alerts.py
"""MVP-036/MVP-044: host disk, backup freshness and audit integrity page the operator (WS-04.12).

The behaviour of each rule is in infrastructure/prometheus/tests/solace_rules_test.yml (promtool). Here: that the rules
exist and read metrics that somebody writes, that node-exporter sees the host but no secret, and one live scrape."""
import asyncio, json, re, secrets, subprocess, time
from pathlib import Path
from uuid import uuid4
import pytest, structlog, yaml
from solace_events.publish_retry import EventPublishRetrier
from solace_events.schemas import CrisisDetectedEvent, EventMetadata

REPO = Path(__file__).resolve().parents[2]
# the references of the compose files, so that a test runs what compose runs
PROMETHEUS_IMAGE = "prom/prometheus:v2.47.0@sha256:c5dd3503828713c4949ae1bccd1d8d69f382c33d441954674a6b78ebe69c3331"
RUNBOOK = (REPO / "docs/runbooks/alerting.md").read_text(encoding="utf-8")
EXPORTER_IMAGE = "prom/node-exporter:v1.8.2@sha256:4032c6d5bfd752342c3e631c2f1de93ba6b86c41db6b167b9a35372c139e7706"
TEXTFILES = "solace_textfile_metrics"
AUDIT_FILE = "solace_audit.prom"      # the name that the nightly `verify --textfile` job writes (WS-03.11)

def _all_rules():
    doc = yaml.safe_load((REPO / "infrastructure/prometheus/rules/solace.yml").read_text(encoding="utf-8"))
    return [r for g in doc["groups"] for r in g["rules"]]

def _rules():
    return {r["alert"]: r for r in _all_rules() if "failing" not in r["labels"]}

def _fragment():
    return yaml.safe_load((REPO / "docker-compose.observability.yml").read_text(encoding="utf-8"))

def _section(title):
    return RUNBOOK.split(f"\n## {title}\n", 1)[1].split("\n## ", 1)[0]

# --- the rules ------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("alert,needle", [("HostDiskUsage", "node_filesystem_avail_bytes"),
    ("BackupStale", 'store="postgres_base"'), ("WalArchiveStale", 'store="postgres_wal"'),
    ("AuditWriteFailures", "solace_audit_write_failures_total"), ("AuditChainVerifyFailed", "solace_audit_chain_verify_ok"),
    ("AuditVerifyTextfileStale", "node_textfile_mtime_seconds"), ("NodeExporterDown", 'up{job="node"}')])
def test_w4_alert_exists(alert, needle):
    rule = _rules()[alert]
    assert needle in rule["expr"] and rule["labels"]["severity"] == "page"

def test_backup_stale_threshold_is_26_hours():
    assert "93600" in _rules()["BackupStale"]["expr"]

@pytest.mark.parametrize("alert,threshold,wait", [
    ("HostDiskUsage", "> 0.80", "10m"), ("NodeExporterDown", "== 0", "5m"), ("BackupStale", "> 93600", "5m"),
    ("WalArchiveStale", "> 1200", "5m"), ("AuditChainVerifyFailed", "== 0", "30m"),
    ("AuditVerifyTextfileStale", "> 93600", "5m")])
def test_thresholds_and_waiting_times(alert, threshold, wait):
    rule = _rules()[alert]
    assert threshold in rule["expr"] and rule["for"] == wait

@pytest.mark.parametrize("alert,store", [("BackupStale", "postgres_base"), ("WalArchiveStale", "postgres_wal")])
def test_a_backup_metric_that_nobody_writes_also_fires(alert, store):
    # without the agent there is no stamp at all, and a comparison with nothing is never true
    selector = f'solace_backup_last_success_timestamp_seconds{{store="{store}"}}[30m]'
    expr = _rules()[alert]["expr"]
    assert f"absent_over_time({selector})" in expr and f"last_over_time({selector})" in expr

def test_the_end_of_the_postgres_certificate_is_announced_30_days_before():
    """WS-04.F6: the CA and the server certificate end together after a year, and then no service reaches the database."""
    rule = _rules()["PostgresCertificateExpires"]
    assert rule["labels"] == {"severity": "page"} and rule["for"] == "5m"
    assert "< 30 * 86400" in rule["expr"] and "min(" in rule["expr"]      # one alert, whichever of the two ends first
    metric, = set(re.findall(r"solace_\w+", rule["expr"]))
    agent = (REPO / "deploy/backup/solace-backup.sh").read_text(encoding="utf-8")
    assert f"CERT_METRIC={metric}\n" in agent
    section = _section("PostgresCertificateExpires")
    assert "secrets.md#renew-the-postgres-certificate" in section and "/textfile/solace_certificates.prom" in section
    renew = (REPO / "docs/runbooks/secrets.md").read_text(encoding="utf-8").split("\n### Renew the Postgres certificate\n", 1)[1].split("\n### ", 1)[0]
    assert "PostgresCertificateExpires" in renew and "deploy.md#stop-the-services-in-order" in renew

def test_the_audit_rule_does_not_take_a_nan_for_a_result():
    # every audited service exports the gauge, as NaN: absent() is never true, only "no 1 from user-service" says so
    expr = _rules()["AuditChainVerifyFailed"]["expr"]
    assert 'absent_over_time((solace_audit_chain_verify_ok{service="user-service"} == 1)[26h:5m])' in expr
    assert "absent(" not in expr

def test_no_rule_reads_the_tip_number():
    # handoffs 588: after a cut the next row lifts the number again, so it proves nothing; --expect-tip does
    assert all("solace_audit_chain_tip_seq" not in r["expr"] for r in _all_rules())

def test_generic_crisis_resources_are_a_warning_off_the_crisis_route():
    # R-12-11: the fallback text was shown, so nobody waits; the operator learns who reaches the crisis path (D-31)
    rule = _rules()["CrisisResourcesLocaleFallback"]
    assert "solace_crisis_resources_fallback_total" in rule["expr"] and "sum by (service, reason)" in rule["expr"]
    assert rule["labels"] == {"severity": "warning"}

def test_only_that_rule_is_not_a_page():
    assert {r["alert"] for r in _all_rules() if r["labels"]["severity"] != "page"} == {"CrisisResourcesLocaleFallback"}

def test_the_rules_use_the_names_and_labels_that_the_code_exports():
    from solace_clinical.resources import CRISIS_RESOURCES_FALLBACK
    from solace_infrastructure.runtime.metrics import AUDIT_WRITE_FAILURES
    from solace_security import audit_runtime
    for counter, alert, own in ((CRISIS_RESOURCES_FALLBACK, "CrisisResourcesLocaleFallback", {"reason"}),
                                (AUDIT_WRITE_FAILURES, "AuditWriteFailures", {"service"})):
        (family,) = counter.describe()
        assert f"{family.name}_total" in _rules()[alert]["expr"] and set(counter._labelnames) == own, alert
    (family,) = audit_runtime.AUDIT_CHAIN_VERIFY_OK.describe()
    assert family.name in _rules()["AuditChainVerifyFailed"]["expr"]
    agent = (REPO / "deploy/backup/solace-backup.sh").read_text(encoding="utf-8")
    metric = re.search(r"^METRIC=(\w+)$", agent, flags=re.M).group(1)
    for alert in ("BackupStale", "WalArchiveStale"):
        assert set(re.findall(r"solace_\w+", _rules()[alert]["expr"])) == {metric}, alert

# --- node-exporter --------------------------------------------------------------------------------------------------

def test_node_exporter_reads_the_textfile_volume():
    frag = _fragment()
    ne = frag["services"]["node-exporter"]
    assert "--collector.textfile.directory=/textfile" in ne["command"]
    assert "solace_textfile_metrics:/textfile:ro" in ne["volumes"] and "ports" not in ne
    assert "solace_textfile_metrics" in frag["volumes"]

def test_node_exporter_sees_the_disks_of_the_host_and_not_its_own():
    ne = _fragment()["services"]["node-exporter"]
    assert ne["image"] == EXPORTER_IMAGE and ne["networks"] == ["monitoring"]
    # with its own /proc it lists the mounts of its container: one full disk would then be four alerts
    assert {"--path.rootfs=/host", "--path.procfs=/host/proc", "--path.sysfs=/host/sys"} <= set(ne["command"])
    # no explicit rslave: Docker uses it for "/" by itself where the host allows it, and refuses an explicit one where not
    assert "/:/host:ro" in ne["volumes"]

def test_node_exporter_cannot_read_a_secret_of_the_host():
    # /host shows it every file, so it must be nobody's reader: 65534, its default, owns the relay password
    from deploy.env.registry import SECRET_READER_UIDS
    ne = _fragment()["services"]["node-exporter"]
    uid, gid = ne["user"].split(":")
    assert int(uid) not in {0, *SECRET_READER_UIDS.values()} and uid == gid == "65533"
    assert "group_add" not in ne and "configs" not in ne and "secrets" not in ne
    assert ne["read_only"] is True and ne["cap_drop"] == ["ALL"] and ne["security_opt"] == ["no-new-privileges:true"]
    assert "cap_add" not in ne and "privileged" not in ne and "pid" not in ne

def test_node_exporter_restarts_and_shows_when_it_hangs():
    ne = _fragment()["services"]["node-exporter"]
    assert ne["restart"] == "unless-stopped"
    assert ne["healthcheck"]["test"] == ["CMD", "wget", "-q", "--spider", "http://127.0.0.1:9100/"]

def test_the_backup_agent_writes_into_the_volume_that_node_exporter_reads():
    backup = yaml.safe_load((REPO / "docker-compose.backup.yml").read_text(encoding="utf-8"))
    assert f"{TEXTFILES}:/textfile" in backup["services"]["pg-backup"]["volumes"]
    # one volume only if both files declare it alike
    assert backup["volumes"][TEXTFILES] == _fragment()["volumes"][TEXTFILES]

def test_prometheus_scrapes_node_exporter():
    cfg = yaml.safe_load((REPO / "infrastructure/prometheus/prometheus.yml").read_text(encoding="utf-8"))
    node = {j["job_name"]: j for j in cfg["scrape_configs"]}["node"]
    assert node["static_configs"][0]["targets"] == ["node-exporter:9100"]

# --- the runbook ----------------------------------------------------------------------------------------------------

def test_the_runbook_says_that_dev_has_no_backup_agent():
    # W4-W5-order.md, 13: both alerts stay on in every dev stack; nobody may silence them there and then in production
    text = " ".join(_section("BackupStale").split())
    assert "development stack" in text and "no backup agent" in text and "Do not silence" in text
    assert "(#backupstale)" in _section("WalArchiveStale")

def test_the_audit_runbook_checks_the_chain_with_the_secrets_loaded():
    # a plain exec has no AUDIT_HMAC_KEY (WS-03.7), and the check would fail for that reason alone
    text = _section("AuditChainVerifyFailed")
    assert "docker compose exec -T user-service /app/docker/entrypoint.sh python -m solace_security.audit_runtime verify" in text
    assert "exec -T user-service python" not in RUNBOOK

def _crisis():
    return CrisisDetectedEvent(user_id=uuid4(), session_id=uuid4(), crisis_level="HIGH", trigger_indicators=["imminent_danger"],
                               detection_layer=1, confidence="0.9", escalation_action="human_escalation",
                               metadata=EventMetadata(correlation_id=uuid4(), source_service="synthetic-service"))

def _lines_of_the_retrier(module):
    """What the shared retrier (WS-06.F3) logs under the prefix that ``module`` gives it: a full queue, then a stop."""
    async def down(event):
        raise ConnectionError

    async def lose_two():
        retrier = EventPublishRetrier(down, service_name="synthetic-service", log_prefix=prefix, max_pending=1)
        retrier.submit(_crisis())
        assert retrier.submit(_crisis()) is False
        await retrier.flush()

    prefix, = re.findall(r'log_prefix="(\w+)"', (REPO / module).read_text(encoding="utf-8"))
    with structlog.testing.capture_logs() as logs:
        asyncio.run(lose_two())
    return {entry["event"] for entry in logs if entry["log_level"] == "critical"}

def test_the_runbook_keeps_the_crisis_services_up_while_the_database_is_down():
    # handoffs 915: what they could not store yet is in their memory only
    text = " ".join(_section("CrisisEventPublishFailures").split())
    assert "Do not stop, restart or redeploy orchestrator-service or safety-service while the database is down" in text
    assert "nor therapy-service or diagnosis-service" in text
    # the first two of each service are losses that it noticed; the third is the only trace of a queue that died with a
    # killed container, so finding none of the first two proves nothing
    for service, module in {"orchestrator": "orchestrator_service/src/events.py", "therapy": "therapy_service/src/main.py",
                            "diagnosis": "diagnosis_service/src/main.py"}.items():
        lost = {f"{service}_crisis_publish_retry_abandoned", f"{service}_crisis_publish_retry_full"}
        assert _lines_of_the_retrier(f"services/{module}") == lost and all(f"`{line}`" in text for line in lost)
    safety, orchestrator = "services/safety_service/src/domain/service.py", "services/orchestrator_service/src/events.py"
    from_code = {"safety_crisis_record_lost": safety, "safety_crisis_record_retry_full": safety,
                 "safety_crisis_record_failed": safety,
                 "orchestrator_crisis_event_publish_failed": orchestrator,
                 "therapy_crisis_event_publish_failed": "services/therapy_service/src/events.py",
                 "diagnosis_crisis_event_publish_failed": "services/diagnosis_service/src/domain/service.py"}
    for line, module in from_code.items():
        assert f"`{line}`" in text and f'"{line}"' in (REPO / module).read_text(encoding="utf-8"), line
    assert "killed" in text and "possibly not paged" in text and "`crisis_alerts`" in text
    # a lost page of any of the four goes to the clinical lead, also when no database outage led the operator to step 6
    assert ("**Escalate** to the on-call clinical lead if the service is safety-service, orchestrator-service, therapy-service "
            "or diagnosis-service, and step 1 still names it") in text

def test_the_runbook_says_when_the_backup_alerts_follow_a_dead_node_exporter():
    # the times are measured in solace_rules_test.yml: an operator who expects 35 takes the blind spot for a lost archive
    text = " ".join(_section("NodeExporterDown").split())
    assert "`WalArchiveStale` follows about 25 minutes after node-exporter stopped, and `BackupStale` after about 35" in text
    wal = " ".join(_section("WalArchiveStale").split())
    assert "30 minutes" not in wal and "about 25 minutes" in wal
    assert "[NodeExporterDown](#nodeexporterdown)" in wal.split("1. ", 1)[1].split(" 2. ", 1)[0]

@pytest.mark.parametrize("alert", ["HostDiskUsage", "AuditChainVerifyFailed", "AuditVerifyTextfileStale"])
def test_the_runbook_says_where_a_resolved_mail_proves_nothing(alert):
    # these three also end when their measurement is lost; the backup alerts go on (absent_over_time)
    assert "**A `RESOLVED` mail does not mean" in _section(alert)

# --- real infrastructure --------------------------------------------------------------------------------------------

@pytest.mark.integration
@pytest.mark.realinfra
def test_promtool_rule_unit_tests_pass():
    out = subprocess.run(["docker", "run", "--rm", "-v", f"{REPO / 'infrastructure' / 'prometheus'}:/etc/prometheus:ro",
                          "--entrypoint", "promtool", PROMETHEUS_IMAGE, "test", "rules", "/etc/prometheus/tests/solace_rules_test.yml"],
                         capture_output=True, text=True, timeout=180)
    assert out.returncode == 0, out.stdout + out.stderr

CHAIN_ALERT = [{"exp_labels": {"severity": "page"}, "exp_annotations": {
    "summary": "The audit chain is broken, or no check has confirmed it for 26 hours",
    "runbook_url": "docs/runbooks/alerting.md#auditchainverifyfailed"}}]

@pytest.mark.integration
@pytest.mark.realinfra
def test_a_day_without_a_good_audit_check_fires_whatever_else_is_exported(tmp_path):
    # Here and not in solace_rules_test.yml: 28 hours of the whole rule file every 15 s take minutes. promtool knows no
    # NaNx20, so user-service is silent from 1h on and exports NaN again, as after a check that cannot run, from 26h on.
    gauge = "solace_audit_chain_verify_ok"
    case = {"rule_files": ["/etc/prometheus/rules/solace.yml"], "evaluation_interval": "5m", "tests": [{
        "interval": "5m",
        "input_series": [
            {"series": f'{gauge}{{job="solace-services",service="user-service"}}', "values": "1x12 _x299 " + "NaN " * 30},
            {"series": f'{gauge}{{job="solace-services",service="memory-service"}}', "values": "NaN " * 340},
            {"series": f'{gauge}{{job="node",instance="node-exporter:9100"}}', "values": "1x340"}],   # the text file
        "alert_rule_test": [{"eval_time": at, "alertname": "AuditChainVerifyFailed", "exp_alerts": alerts}
                            for at, alerts in (("26h", []), ("27h", []), ("28h", CHAIN_ALERT))]}]}
    (tmp_path / "day.yml").write_text(yaml.safe_dump(case, width=100_000), encoding="utf-8")
    tmp_path.chmod(0o755)
    out = subprocess.run(["docker", "run", "--rm", "--user", "0", "-v", f"{REPO / 'infrastructure' / 'prometheus'}:/etc/prometheus:ro",
                          "-v", f"{tmp_path}:/day:ro", "--entrypoint", "promtool", PROMETHEUS_IMAGE, "test", "rules", "/day/day.yml"],
                         capture_output=True, text=True, timeout=180)
    assert out.returncode == 0, out.stdout + out.stderr

@pytest.mark.integration
@pytest.mark.realinfra
def test_a_lost_audit_result_file_fires_for_two_weeks(tmp_path):
    # Not in solace_rules_test.yml for the same reason. The file is seen for 25 minutes, and then it is gone.
    alert = [{"exp_labels": {"severity": "page"}, "exp_annotations": {
        "summary": "The nightly check of the audit chain has written no result for 26 hours",
        "runbook_url": "docs/runbooks/alerting.md#auditverifytextfilestale"}}]
    series = 'node_textfile_mtime_seconds{job="node",instance="node-exporter:9100",file="/textfile/%s"}'
    case = {"rule_files": ["/etc/prometheus/rules/solace.yml"], "evaluation_interval": "30m", "tests": [
        {"interval": "5m",
         "input_series": [{"series": series % AUDIT_FILE, "values": "0x5 stale"}],
         "alert_rule_test": [{"eval_time": at, "alertname": "AuditVerifyTextfileStale", "exp_alerts": alerts}
                             for at, alerts in (("26h", []), ("27h", alert), ("47h", alert), ("49h", alert), ("60h", alert),
                                                ("13d", alert), ("14d2h", []))]},
        # a job that writes every night stays silent, also long after its first file, and one that comes back ends it
        {"interval": "1h",
         "input_series": [{"series": series % AUDIT_FILE, "values": "0x23 86400x23 172800x95 518400x20"}],
         "alert_rule_test": [{"eval_time": at, "alertname": "AuditVerifyTextfileStale", "exp_alerts": alerts}
                             for at, alerts in (("47h", []), ("73h", []), ("77h", alert), ("143h", alert), ("144h30m", []))]}]}
    (tmp_path / "weeks.yml").write_text(yaml.safe_dump(case, width=100_000), encoding="utf-8")
    tmp_path.chmod(0o755)
    out = subprocess.run(["docker", "run", "--rm", "--user", "0", "-v", f"{REPO / 'infrastructure' / 'prometheus'}:/etc/prometheus:ro",
                          "-v", f"{tmp_path}:/weeks:ro", "--entrypoint", "promtool", PROMETHEUS_IMAGE, "test", "rules", "/weeks/weeks.yml"],
                         capture_output=True, text=True, timeout=180)
    assert out.returncode == 0, out.stdout + out.stderr

@pytest.fixture
def stack(tmp_path):
    """Prometheus and node-exporter of the real compose files, without a published port."""
    from deploy.env.registry import write_synthetic_env
    from tests.deploy.conftest import ComposeProject
    env_file, no_ports = tmp_path / "compose.env", tmp_path / "no-ports.yml"
    write_synthetic_env(env_file, profile="dev", environment="development")
    with env_file.open("a", encoding="utf-8") as handle:   # compose resolves alertmanager too, which this test never starts
        handle.write("ALERTMANAGER_EMAIL_TO='ops@example.test'\nALERTMANAGER_SMTP_SMARTHOST='mailpit:1025'\n")
    no_ports.write_text("services:\n  prometheus:\n    ports: !reset []\n", encoding="utf-8")
    project = ComposeProject(f"solace-ws0412-{secrets.token_hex(4)}", env_file,
                             files=["docker-compose.yml", "docker-compose.observability.yml", str(no_ports)])
    try:
        yield project
    finally:
        project.down()

def _query(project, expr):
    # promtool prints one `{labels} => value @[time]` line per series
    out = project.call("prometheus", "promtool", "query", "instant", "http://localhost:9090", expr)
    return dict(re.match(r"(.*) => (\S+) @\[", line).groups() for line in out.splitlines() if " => " in line)

def _wait_for(project, expr, *, timeout=90):
    deadline = time.monotonic() + timeout
    while not (found := _query(project, expr)) and time.monotonic() < deadline:
        time.sleep(3)
    return found

@pytest.mark.integration
@pytest.mark.realinfra
def test_prometheus_sees_the_host_disk_and_the_textfiles(stack):
    stack.up(["prometheus", "node-exporter"])
    now = int(time.time())
    # the writers replace their file as root and leave it world-readable
    files = {"solace_backup.prom": f'solace_backup_last_success_timestamp_seconds{{store="postgres_base"}} {now - 100000}\n'
                                   f'solace_backup_last_success_timestamp_seconds{{store="postgres_wal"}} {now}\n',
             AUDIT_FILE: "solace_audit_chain_verify_ok 1\n"}
    for name, text in files.items():
        subprocess.run(["docker", "run", "--rm", "-i", "--user", "0", "--network", "none", "--entrypoint", "/bin/sh", "-v",
                        f"{stack.name}_{TEXTFILES}:/textfile", EXPORTER_IMAGE, "-c", f"cat >/textfile/{name}"],
                       input=text, text=True, check=True, capture_output=True, timeout=120)
    # one wait per file: a scrape can fall between the two writes
    assert _wait_for(stack, 'solace_backup_last_success_timestamp_seconds{job="node"}')
    assert _wait_for(stack, f'node_textfile_mtime_seconds{{file="/textfile/{AUDIT_FILE}"}}')
    assert list(_query(stack, 'up{job="node"}').values()) == ["1"]
    # the real metric names and labels satisfy the rules' own expressions, up to the threshold
    rules = _rules()
    usage = _query(stack, rules["HostDiskUsage"]["expr"].replace("> 0.80", ">= 0"))
    mounts = {re.search(r'mountpoint="([^"]*)"', labels).group(1) for labels in usage}
    assert "/" in mounts and not mounts & {"/textfile", "/etc/hosts", "/etc/hostname", "/etc/resolv.conf"}, mounts
    assert _query(stack, rules["BackupStale"]["expr"]) and not _query(stack, rules["WalArchiveStale"]["expr"])
    assert _query(stack, rules["AuditVerifyTextfileStale"]["expr"].replace("> 93600", "< 600"))
    loaded = json.loads(stack.call("prometheus", "wget", "-qO-", "http://localhost:9090/api/v1/rules"))["data"]["groups"]
    health = {r["name"]: (r["health"], r.get("lastError")) for g in loaded for r in g["rules"]}
    assert set(rules) <= set(health) and {h for h, _ in health.values()} <= {"ok", "unknown"}, health
    # it runs as the uid that owns nothing, also in the container
    assert stack.call("node-exporter", "id", "-u").strip() == "65533"
