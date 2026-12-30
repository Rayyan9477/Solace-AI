# tests/bootstrap/test_mvp_036_alert_rules.py
"""MVP-036 (part 2): crisis-path alert rules exist, reference real metric names, carry no user data,
fire under promtool series fixtures, and Alertmanager routes them to the ops mailbox.

Live delivery (Prometheus -> Alertmanager -> SMTP) is proved by WS-05.9 on the e2e stack (R-11, R-18)."""
import ast, math, re, subprocess, time, uuid
from functools import partial
from pathlib import Path
import pytest, yaml

REPO = Path(__file__).resolve().parents[2]
# the references of the compose files, so that a test runs what compose runs
ALERTMANAGER_IMAGE = "prom/alertmanager:v0.27.0@sha256:e13b6ed5cb929eeaee733479dce55e10eb3bc2e9c4586c705a4e8da41e5eacf5"
PROMETHEUS_IMAGE = "prom/prometheus:v2.47.0@sha256:c5dd3503828713c4949ae1bccd1d8d69f382c33d441954674a6b78ebe69c3331"
RULES = REPO / "infrastructure/prometheus/rules/solace.yml"
RULE_TESTS = REPO / "infrastructure/prometheus/tests/solace_rules_test.yml"
ALERTMANAGER_DIR = REPO / "infrastructure/alertmanager"
W1_ALERTS = {"CrisisAlertDeliveryFailed": "solace_crisis_alert_delivery_total", "CrisisOutboxBacklog": "solace_outbox_oldest_pending_seconds",
             "NotificationConsumerLag": "solace_consumer_lag", "CrisisConsumerStalled": "solace_consumer_lag", "DLQUnresolved": "solace_dlq_unresolved",
             "CrisisAlertsUnacknowledged": "solace_crisis_alerts_unacknowledged", "CrisisEventPublishFailures": "solace_event_publish_failures_total",
             "ServiceNotReady": "solace_service_ready",
             # D-26 and session revocation: requested by WS-07.7 and WS-07.5
             "RateLimitBackendErrors": "solace_rate_limit_backend_errors_total",
             "TokenRevocationCheckErrors": "solace_token_revocation_check_errors_total",
             # R-13-4, WS-13.F7: below HIGH the summary is the only notice a clinician gets
             "MonitoringAlertDeliveryFailed": "solace_monitoring_alert_delivery_total",
             # WS-04.F5: a turn at risk that failed is an HTTP 200 since WS-15.F2
             "TherapyTurnsFailedAtRisk": "solace_therapy_failed_turns_total",
             # a renamed or unexported gauge would silence a crisis rule for ever
             "CrisisMetricMissing": "solace_crisis_alerts_unacknowledged",
             # WS-14.F7: without a primary on call only the backups or the fallback mailbox get the next page
             "NoPrimaryOnCall": "solace_on_call_primaries",
             # WS-09.F7: a model that refuses every request leaves templates and the lexicon, and /ready was green
             "LlmAnswersLost": "solace_llm_fallback_total"}
CRISIS_PATH = {"CrisisAlertDeliveryFailed", "CrisisOutboxBacklog", "NotificationConsumerLag", "CrisisConsumerStalled", "DLQUnresolved",
               "CrisisAlertsUnacknowledged", "CrisisEventPublishFailures", "CrisisMetricMissing", "TherapyTurnsFailedAtRisk",
               "NoPrimaryOnCall", "LogPipelineDown"}   # WS-04.14: without the log pipeline no alert on a CRITICAL line fires
HEALTHCHECK = ["CMD", "wget", "-q", "--spider", "http://127.0.0.1:9093/-/healthy"]
COUNTER_ALERTS = ("CrisisAlertDeliveryFailed", "CrisisEventPublishFailures", "RateLimitBackendErrors", "TokenRevocationCheckErrors",
                  "MonitoringAlertDeliveryFailed", "TherapyTurnsFailedAtRisk",
                  "AuditWriteFailures", "CrisisResourcesLocaleFallback")   # the last two: WS-04.12

def _all_rules():
    return [r for g in yaml.safe_load(RULES.read_text(encoding="utf-8"))["groups"] for r in g["rules"]]

def _rules():
    # a counter alert has a second rule of the same name, labelled failing="now"
    return {r["alert"]: r for r in _all_rules() if "failing" not in r["labels"]}

def test_every_w1_alert_exists_and_uses_its_metric():
    rules = _rules()
    for alert, metric in W1_ALERTS.items():
        assert metric in rules[alert]["expr"], alert
        assert rules[alert]["labels"]["severity"] == "page"
    assert 'up{job="solace-services"} == 0' in rules["ServiceNotReady"]["expr"]

def test_only_the_crisis_path_rules_carry_the_crisis_label():
    # Alertmanager repeats path="crisis" every hour, everything else every four
    assert {a for a, r in _rules().items() if r["labels"].get("path") == "crisis"} == CRISIS_PATH

def test_crisis_review_f13_lag_rules_use_max_and_the_stall_rule_fires_on_any_lag():
    rules = _rules()
    for alert in ("NotificationConsumerLag", "CrisisConsumerStalled"):
        assert rules[alert]["expr"].lstrip().startswith("max by (group, topic)"), alert   # several planes export the pair
    stalled = rules["CrisisConsumerStalled"]
    assert 'topic="solace.safety"' in stalled["expr"] and stalled["expr"].rstrip().endswith("> 0")
    assert stalled["for"] == "3m" and stalled["labels"]["path"] == "crisis"

def test_counter_alerts_also_catch_a_series_born_at_one():
    # increase() is 0 for a labelled counter whose first sample is already 1: without the second arm the
    # first failed crisis page would alert nobody
    for alert in COUNTER_ALERTS:
        expr = _rules()[alert]["expr"]
        assert "increase(" in expr and re.search(r"\bor\b[\s\S]*\bunless\b[\s\S]*offset 5m", expr), alert

def test_an_alert_outlives_a_relay_outage_and_a_restart_of_the_exporting_service():
    # Alertmanager drops an alert that ends before its first mail got out, and a relay outage can last longer than that
    rules = _rules()
    for alert in COUNTER_ALERTS:
        assert rules[alert]["keep_firing_for"] == "1h", alert
    # a gauge disappears while its service restarts: that must not mail RESOLVED
    for alert in ("CrisisOutboxBacklog", "NotificationConsumerLag", "CrisisConsumerStalled", "DLQUnresolved", "NoPrimaryOnCall"):
        assert rules[alert]["keep_firing_for"] == "5m", alert

def test_a_failure_during_the_one_hour_hold_changes_the_alertmanager_group():
    # Alertmanager mails a group again before repeat_interval only when its set of alerts changes. The held alert
    # does not change on a new failure, so an unheld twin must come back, in the same group and route.
    twins = {r["alert"]: r for r in _all_rules() if r["labels"].get("failing") == "now"}
    assert set(twins) == set(COUNTER_ALERTS)
    assert len(_all_rules()) == len(_rules()) + len(twins)
    for alert, twin in twins.items():
        held = _rules()[alert]
        assert "keep_firing_for" not in twin and "for" not in twin, alert
        assert twin["expr"] == held["expr"], alert
        assert twin["labels"] == {**held["labels"], "failing": "now"}, alert
        assert twin["annotations"]["runbook_url"] == held["annotations"]["runbook_url"], alert

def test_ws09_f7_the_llm_alert_counts_failures_and_not_an_llm_that_is_switched_off():
    # until the BAA is recorded (LLM_PHI_EGRESS_APPROVED) every turn counts one of these three: that is no failure
    [reasons] = re.findall(r'reason=~"([^"]+)"', _rules()["LlmAnswersLost"]["expr"])
    counted = set(reasons.split("|"))
    assert not counted & {"disabled", "not_configured", "unavailable"}
    assert counted >= {"timeout", "provider_error", "setting_refused", "empty_response", "truncated", "stopped", "invalid_response", "error"}

SCRAPE = 15                       # prometheus.yml: scrape_interval and evaluation_interval
FAILING_NOW = 300                 # the [5m] and offset 5m of the counter rules

def _group_intervals():
    """group_interval in seconds of every route, inherited as Alertmanager does it."""
    root = yaml.safe_load((ALERTMANAGER_DIR / "alertmanager.yml.tmpl").read_text(encoding="utf-8"))["route"]
    seconds = lambda text: int(text[:-1]) * {"s": 1, "m": 60}[text[-1]]
    return [seconds(r.get("group_interval", root["group_interval"])) for r in [root, *root["routes"]]]

def test_alertmanager_looks_at_a_group_while_every_failing_now_episode_lasts():
    # increase() needs the sample before the failure, so failing="now" can end 285 s after it began. Alertmanager
    # compares a group only once per group_interval: with 5m an episode can fit between two looks and is never mailed.
    cfg = yaml.safe_load((REPO / "infrastructure/prometheus/prometheus.yml").read_text(encoding="utf-8"))["global"]
    assert cfg == {"scrape_interval": f"{SCRAPE}s", "evaluation_interval": f"{SCRAPE}s"}
    for alert in COUNTER_ALERTS:
        windows = re.findall(r"\[(\w+)\]|offset (\w+)", _rules()[alert]["expr"])
        arms = _rules()[alert]["expr"].count("increase(")      # one pair for each counter of the rule
        assert windows == [("5m", ""), ("", "5m")] * arms, alert
    # two looks per episode, so that one failed mail does not lose it
    assert max(_group_intervals()) * 2 <= FAILING_NOW - SCRAPE

def test_the_summary_alert_is_held_longer_than_the_longest_pause_between_two_tries():
    # else it would mail RESOLVED while a clinician still has not got the summary
    source = (REPO / "services/notification-service/src/domain/monitoring.py").read_text(encoding="utf-8")
    seconds = {n: int(v) for n, v in re.findall(r"^(RISK_DIGEST_\w+_SECONDS) = (\d+)$", source, flags=re.M)}
    assert _rules()["MonitoringAlertDeliveryFailed"]["keep_firing_for"] == "1h"
    # two sweeps: the pause can end just after one of them, and the next takes a moment to fail
    assert seconds["RISK_DIGEST_MAX_PAUSE_SECONDS"] + 2 * seconds["RISK_DIGEST_SWEEP_SECONDS"] < FAILING_NOW - SCRAPE + 3600

def test_annotations_never_template_user_data():
    for rule in _all_rules():
        text = yaml.safe_dump(rule.get("annotations", {}))
        assert not re.search(r"\$labels\.(user_id|email|message|session_id)", text), rule["alert"]

def test_annotations_template_only_infrastructure_labels():
    for rule in _all_rules():
        used = set(re.findall(r"\$labels\.(\w+)", yaml.safe_dump(rule["annotations"], width=10_000)))
        # reason: a fixed code of the counter (unsupported_locale, unknown_locale), never the locale itself
        assert used <= {"service", "group", "topic", "channel", "mountpoint", "reason"}, rule["alert"]

def test_the_limiter_of_the_sockets_counts_as_the_same_backend():
    """WS-04.F6: Redis is one cause, so the chat over a WebSocket that runs without a limit fires the same alert, not a second one."""
    expr = _rules()["RateLimitBackendErrors"]["expr"]
    for metric in ("solace_rate_limit_backend_errors_total", "solace_ws_limiter_errors_total"):
        assert expr.count(metric) == 3, metric
    assert "`solace_ws_limiter_errors_total`" in _section("RateLimitBackendErrors")
    websocket = (REPO / "services/orchestrator_service/src/websocket.py").read_text(encoding="utf-8")
    assert '"solace_ws_limiter_errors_total"' in websocket and "WS_LIMITER_ERRORS.inc()" in websocket

def test_turns_that_do_not_reach_memory_are_mailed_when_they_last():
    """WS-04.F6. One message is a passing fault; a row of them is a memory service that takes nothing."""
    rule = _rules()["MemoryWritesFailing"]
    assert rule["expr"] == "sum by (service) (increase(solace_orchestrator_memory_write_failures_total[15m])) > 5"
    assert rule["labels"] == {"severity": "page"} and rule["keep_firing_for"] == "1h"
    node = (REPO / "services/orchestrator_service/src/langgraph/memory_node.py").read_text(encoding="utf-8")
    assert '"solace_orchestrator_memory_write_failures_total"' in node and "MEMORY_WRITE_FAILURES.inc()" in node
    assert "`memory_write_failed`" in _section("MemoryWritesFailing")

def test_every_alert_has_a_runbook_section():
    doc = (REPO / "docs/runbooks/alerting.md").read_text(encoding="utf-8").lower()
    for alert, rule in _rules().items():
        path, anchor = rule["annotations"]["runbook_url"].split("#")
        assert path == "docs/runbooks/alerting.md"
        assert anchor == alert.lower() and f"## {alert.lower()}\n" in doc, alert

def _section(title):
    doc = (REPO / "docs/runbooks/alerting.md").read_text(encoding="utf-8")
    return doc.split(f"\n## {title}\n", 1)[1].split("\n## ", 1)[0]

CRISIS_PUBLISHERS = {"safety-service", "orchestrator-service", "therapy-service", "diagnosis-service"}
_PUBLISHING = {"CrisisDetectedEvent", "EscalationTriggeredEvent", "EventPublishRetrier"}   # of solace_events

def _publishes_crises(sources):
    """Whether the modules of one service build an event that pages, or something that keeps one in memory for another try.

    Followed through ``import ... as`` and through subclasses, also those of another module of the service."""
    trees, names = [ast.parse(source) for source in sources], set(_PUBLISHING)
    def named(node):
        return isinstance(node, ast.Name | ast.Attribute) and ast.unparse(node).rsplit(".", 1)[-1] in names
    while True:
        before = len(names)
        for node in (n for tree in trees for n in ast.walk(tree)):
            if isinstance(node, ast.ImportFrom):
                names |= {a.asname for a in node.names if a.asname and a.name in names}
            elif isinstance(node, ast.ClassDef) and any(map(named, node.bases)):
                names.add(node.name)
        if len(names) == before:
            return any(isinstance(n, ast.Call) and named(n.func) for tree in trees for n in ast.walk(tree))

def _crisis_publishers():
    """The services that publish crisis events, by their name in compose."""
    return {service.name.replace("_", "-") for service in (REPO / "services").iterdir() if _publishes_crises(
        [path.read_text(encoding="utf-8") for path in service.glob("src/**/*.py")])}

@pytest.mark.parametrize("sources,publishes", [
    (["from solace_events.schemas import CrisisDetectedEvent as Page\nPage(level=1)"], True),
    (["from solace_events import schemas\nschemas.CrisisDetectedEvent(level=1)"], True),
    (["from .events import Mine as Ours\nOurs(plane)",
      "from solace_events.publish_retry import EventPublishRetrier as Base\nclass Mine(Base): ..."], True),
    (["from solace_events.schemas import CrisisDetectedEvent as Page\ndef read(event: Page): return Page.model_fields"], False),
    (["class Mine: ...\nMine()"], False)])
def test_the_search_for_publishers_follows_aliases_and_subclasses(sources, publishes):
    assert _publishes_crises(sources) is publishes

def test_the_search_finds_every_service_that_publishes_crisis_events():
    # a new publisher, or one that the search misses, fails here: then its name goes into the runbook too
    assert _crisis_publishers() == CRISIS_PUBLISHERS

@pytest.mark.parametrize("title,needles", [
    ("CrisisOutboxBacklog", ("**Escalate**",)), ("DLQUnresolved", ("A group `outbox:<service>`",)),
    ("CrisisEventPublishFailures", ("5. ", "**Escalate**")), ("ContainerUnhealthy", ("5. ", "**Escalate**")),
    ("CrisisRecordLost", ("3. ",))])
def test_the_runbook_names_every_service_that_publishes_crisis_events(title, needles):
    """WS-13.F9: a service that is left out sends the operator to its owner, and no clinician hears of the page."""
    publishers = _crisis_publishers()
    assert publishers >= CRISIS_PUBLISHERS   # so the search works
    lines = [line for line in _section(title).splitlines() if line.startswith(needles)]
    assert len(lines) == len(needles), title
    for line in lines:
        assert {name for name in publishers if name not in line} == set(), (title, line[:40])
    assert not re.search(r"\b(these|those) two\b|\bthe two services\b", _section(title)), title

def test_the_runbook_leads_from_an_undelivered_event_to_the_person():
    # the metric counts, and names nobody: without the command the operator has no user id for the clinician
    command = "docker compose exec -T notification-service /app/docker/entrypoint.sh python -m src.crisis_lookup {} --operator"
    for title, view in (("DLQUnresolved", "dead-letters"), ("CrisisOutboxBacklog", "unsent-events")):
        section = _section(title)
        assert command.format(view) in section and "by phone" in section and "(crisis-escalation.md#" in section, title
    # a consumer that stands still or is slow: the event is in Kafka, so only this command names the person
    for title in ("CrisisConsumerStalled", "NotificationConsumerLag"):
        section = _section(title)
        assert command.format("unsent-events") in section and "by phone" in section, title
        assert "(crisis-escalation.md#the-event-was-never-sent)" in section, title
    # a notification-service that is down cannot run the command
    assert "(crisis-escalation.md#when-no-notification-container-runs)" in _section("ServiceNotReady")
    # every unsent crisis event goes to the clinical lead, whichever service it was
    escalate = _section("DLQUnresolved").split("**Escalate**", 1)[1]
    assert "whichever service" in escalate and "crisis event" in escalate

@pytest.mark.parametrize("alert", COUNTER_ALERTS)
def test_the_runbook_of_a_held_alert_asks_whether_the_failure_still_happens(alert):
    # the mail stays "firing" for an hour after the last failure, so the text must not say or imply "now"
    meaning, checks = _section(alert).split("**First checks**")
    assert "in the last 5 minutes" not in meaning and "last hour" in meaning
    still = f'ALERTS{{alertname="{alert}",failing="now"}}'
    # the alert, not a bare increase(): that is 0 for the first failure after a start, and would read as "it stopped"
    # it comes first, except where a person may be waiting: there the first question is who looks after them
    step = 2 if alert == "CrisisAlertDeliveryFailed" else 1
    line = re.search(rf"^{step}\. .*$", checks, flags=re.M).group(0)
    assert still in line and "[Is it still happening]" in line
    # escalation that waits must wait for the failure, not for the alert
    escalate = checks.split("**Escalate**")[1]
    assert "minutes" not in escalate or "step 1" in escalate

def test_the_runbook_tells_how_to_see_another_undelivered_page_while_the_alert_fires():
    # failures close together are one failing="now" episode: they send no mail of their own
    section = _section("CrisisAlertDeliveryFailed")
    assert 'sum by (channel) (solace_crisis_alert_delivery_total{outcome="failed"})' in section
    assert "every few minutes" in section and "RESOLVED" in section

def test_the_runbook_gives_the_whole_time_in_which_a_new_failure_can_go_unmailed():
    # not only the 5 minutes until failing="now" ends: Alertmanager must also have looked at the group in between
    silent = SCRAPE + FAILING_NOW + SCRAPE + max(_group_intervals())
    texts = {t: _section(t) for t in ("Work on an alert", "What alerting cannot see", "CrisisAlertDeliveryFailed")}
    for title, text in texts.items():
        assert f"less than {math.ceil(silent / 60)} minutes after the last one" in text, title
        assert not re.search(r"5 minutes (apart|of the last one)", text), title
    # a failure during a mail outage has no such bound
    assert "mail outage" in texts["Work on an alert"] and "mail outage" in texts["CrisisAlertDeliveryFailed"]

STRICT_FILES = ["docker-compose.yml", "docker-compose.prod.yml", "docker-compose.observability.yml", "docker-compose.backup.yml"]

def test_runbook_commands_use_the_production_env_file_and_every_strict_compose_file():
    # without them `up` interpolates another .env and `docker compose ps alertmanager` answers "no such service"
    doc = (REPO / "docs/runbooks/alerting.md").read_text(encoding="utf-8")
    exports = dict(re.findall(r"^export (COMPOSE_\w+)=(\S+)$", doc, flags=re.M))
    assert exports == {"COMPOSE_ENV_FILES": "/etc/solace/production.env", "COMPOSE_FILE": ":".join(STRICT_FILES)}
    assert doc.index("export COMPOSE_") < doc.index("docker compose ")
    # -f or --env-file on one command would replace the exported values
    assert not re.search(r"docker compose (-f|--file|--env-file)", doc)

def test_runbook_says_that_the_relay_password_is_a_file():
    # strict ignores the env line: a login set next to it leaves Alertmanager in a restart loop (WS-03.7)
    setup = _section("Set up")
    row = next(line for line in setup.splitlines() if line.startswith("| `ALERTMANAGER_SMTP_USERNAME`"))
    assert "ALERTMANAGER_SMTP_PASSWORD" not in row and "password file" in row
    note = next(line for line in setup.splitlines() if "`SOLACE_SECRETS_DIR`" in line)
    assert "`ALERTMANAGER_SMTP_PASSWORD`" in note and "ignore" in note and "empty one means no login" in note
    assert "docker compose up -d --force-recreate" in note

def test_fragment_header_gives_the_full_start_command():
    header = (REPO / "docker-compose.observability.yml").read_text(encoding="utf-8").split("\nservices:")[0]
    assert "docker compose --env-file /etc/solace/production.env " + " ".join(f"-f {f}" for f in STRICT_FILES) + " up -d" in header

def test_every_alert_has_a_firing_and_a_silent_promtool_case():
    cases = [c for t in yaml.safe_load(RULE_TESTS.read_text(encoding="utf-8"))["tests"] for c in t["alert_rule_test"]]
    for alert in _rules():
        fires = {bool(c["exp_alerts"]) for c in cases if c["alertname"] == alert}
        assert fires == {True, False}, alert

def test_prometheus_loads_rules_and_alertmanager():
    cfg = yaml.safe_load((REPO / "infrastructure/prometheus/prometheus.yml").read_text(encoding="utf-8"))
    assert "/etc/prometheus/rules/*.yml" in cfg["rule_files"]
    assert cfg["alerting"]["alertmanagers"][0]["static_configs"][0]["targets"] == ["alertmanager:9093"]

def test_scrape_keeps_the_services_own_service_label():
    # otherwise every alert mail carries a second exported_service label
    cfg = yaml.safe_load((REPO / "infrastructure/prometheus/prometheus.yml").read_text(encoding="utf-8"))
    assert {j["job_name"]: j.get("honor_labels") for j in cfg["scrape_configs"]}["solace-services"] is True

def test_fragment_adds_alertmanager_without_redefining_base_services():
    frag = yaml.safe_load((REPO / "docker-compose.observability.yml").read_text(encoding="utf-8"))
    base = yaml.safe_load((REPO / "docker-compose.yml").read_text(encoding="utf-8"))
    am = frag["services"]["alertmanager"]
    assert am["image"] == ALERTMANAGER_IMAGE and "ports" not in am
    for name, svc in frag["services"].items():
        if name in base["services"]:
            assert "image" not in svc and "build" not in svc, name

def test_fragment_wires_the_render_script_the_monitoring_network_and_the_storage():
    frag = yaml.safe_load((REPO / "docker-compose.observability.yml").read_text(encoding="utf-8"))
    base = yaml.safe_load((REPO / "docker-compose.yml").read_text(encoding="utf-8"))
    am = frag["services"]["alertmanager"]
    assert am["entrypoint"] == ["/bin/sh", "/etc/alertmanager-src/render-config.sh"] and "command" not in am
    # monitoring: Prometheus and the relay; logs: the ruler of Loki (WS-04.14)
    assert am["networks"] == ["monitoring", "logs"] and "monitoring" in base["services"]["prometheus"]["networks"]
    assert am["volumes"] == ["./infrastructure/alertmanager:/etc/alertmanager-src:ro", "alertmanager_data:/alertmanager"]
    assert "alertmanager_data" in frag["volumes"]
    assert am["tmpfs"] == ["/run/alertmanager:uid=65534,gid=65534,mode=0700"]
    assert am["restart"] == "unless-stopped"
    assert am["environment"]["ALERTMANAGER_SMTP_REQUIRE_TLS"] == "${ALERTMANAGER_SMTP_REQUIRE_TLS:-true}"

def test_fragment_reports_a_hung_alertmanager_as_unhealthy():
    am = yaml.safe_load((REPO / "docker-compose.observability.yml").read_text(encoding="utf-8"))["services"]["alertmanager"]
    assert am["healthcheck"]["test"] == HEALTHCHECK

def test_render_script_defaults_to_tls_and_ends_by_starting_alertmanager():
    script = (ALERTMANAGER_DIR / "render-config.sh").read_text(encoding="utf-8")
    assert "_tls=${ALERTMANAGER_SMTP_REQUIRE_TLS:-true}\n" in script
    assert script.rstrip().splitlines()[-1] == \
        'exec /bin/alertmanager --config.file="$dir/alertmanager.yml" --storage.path=/alertmanager'

def test_fragment_never_defaults_the_recipient_or_the_relay():
    env = yaml.safe_load((REPO / "docker-compose.observability.yml").read_text(encoding="utf-8"))["services"]["alertmanager"]["environment"]
    for name in ("ALERTMANAGER_EMAIL_TO", "ALERTMANAGER_SMTP_SMARTHOST"):
        assert env[name].startswith("${" + name + ":?"), name

def test_render_script_has_unix_line_endings():
    assert b"\r" not in (ALERTMANAGER_DIR / "render-config.sh").read_bytes()

@pytest.mark.integration
@pytest.mark.realinfra
def test_promtool_rule_unit_tests_pass():
    out = subprocess.run(["docker", "run", "--rm", "-v", f"{REPO / 'infrastructure' / 'prometheus'}:/etc/prometheus:ro",
                          "--entrypoint", "promtool", PROMETHEUS_IMAGE, "test", "rules", "/etc/prometheus/tests/solace_rules_test.yml"],
                         capture_output=True, text=True, timeout=600)  # about 200 s on a busy machine
    assert out.returncode == 0, out.stdout + out.stderr

VALID_ENV = {"ALERTMANAGER_EMAIL_TO": "ops@example.test", "ALERTMANAGER_EMAIL_FROM": "alerts@example.test",
             "ALERTMANAGER_SMTP_SMARTHOST": "smtp.example.test:587", "ALERTMANAGER_SMTP_REQUIRE_TLS": "true"}
RENDER = "/bin/sh /etc/alertmanager-src/render-config.sh"
CONFIG = "/run/alertmanager/alertmanager.yml"

def _tmpfs():
    # the image runs as nobody and has no /run, so the config directory is a tmpfs: the one of the fragment
    frag = yaml.safe_load((REPO / "docker-compose.observability.yml").read_text(encoding="utf-8"))
    (tmpfs,) = frag["services"]["alertmanager"]["tmpfs"]
    return ["--tmpfs", tmpfs]

def _alertmanager(env, script):
    args = ["docker", "run", "--rm", *_tmpfs(), "-v", f"{ALERTMANAGER_DIR}:/etc/alertmanager-src:ro"]
    for name, value in env.items():
        args += ["-e", f"{name}={value}"]
    return subprocess.run([*args, "--entrypoint", "/bin/sh", ALERTMANAGER_IMAGE, "-c", script],
                          capture_output=True, text=True, timeout=180)

@pytest.mark.integration
@pytest.mark.realinfra
def test_rendered_alertmanager_config_is_valid():
    out = _alertmanager(VALID_ENV, f"RENDER_ONLY=1 {RENDER} && amtool check-config {CONFIG}")
    assert out.returncode == 0, out.stdout + out.stderr

@pytest.mark.integration
@pytest.mark.realinfra
def test_alertmanager_starts_again_after_a_restart_of_its_container():
    """A plain tmpfs is root's own at the second start: the config could not be written, and no alert was mailed after a
    crash or a reboot (found by the restore drill of WS-05.17)."""
    env = [arg for name, value in VALID_ENV.items() for arg in ("-e", f"{name}={value}")]
    name = f"alertmanager-restart-{uuid.uuid4().hex[:8]}"
    docker = partial(subprocess.run, capture_output=True, text=True, timeout=60)
    docker(["docker", "run", "-d", "--name", name, *_tmpfs(), "-v", f"{ALERTMANAGER_DIR}:/etc/alertmanager-src:ro", *env,
            "--entrypoint", "/bin/sh", ALERTMANAGER_IMAGE, "/etc/alertmanager-src/render-config.sh"], check=True)
    try:
        for start in ("first", "second", "third"):
            if start != "first":
                docker(["docker", "restart", "-t", "5", name], check=True)
            deadline = time.monotonic() + 30
            while (ready := docker(["docker", "exec", name, *HEALTHCHECK[1:]])).returncode and time.monotonic() < deadline:
                time.sleep(0.5)
            assert ready.returncode == 0, f"{start} start: {docker(['docker', 'logs', '--tail', '5', name]).stderr}"
    finally:
        docker(["docker", "rm", "-f", "-v", name])

@pytest.mark.integration
@pytest.mark.realinfra
def test_rendered_config_mails_every_alert_and_repeats_crisis_alerts_hourly():
    out = _alertmanager(VALID_ENV, f"RENDER_ONLY=1 {RENDER} && cat {CONFIG}")
    assert out.returncode == 0, out.stderr
    cfg = yaml.safe_load(out.stdout)
    assert cfg["global"] == {"smtp_smarthost": "smtp.example.test:587", "smtp_from": "alerts@example.test", "smtp_require_tls": True}
    root, (crisis,) = cfg["route"], cfg["route"]["routes"]
    assert root["group_by"] == ["alertname", "service"]
    assert (root["group_wait"], root["group_interval"], root["repeat_interval"]) == ("30s", "1m", "4h")
    assert crisis["matchers"] == ['path="crisis"'] and crisis["repeat_interval"] == "1h" and "group_interval" not in crisis
    (receiver,) = cfg["receivers"]
    assert root["receiver"] == receiver["name"] and crisis.get("receiver", receiver["name"]) == receiver["name"]
    (mail,) = receiver["email_configs"]
    assert mail["to"] == "ops@example.test" and mail["send_resolved"] is True
    assert mail["headers"]["Subject"] == "[Solace ALERT {{ .Status | toUpper }}] {{ .CommonLabels.alertname }} {{ .CommonLabels.service }}"

@pytest.mark.integration
@pytest.mark.realinfra
@pytest.mark.parametrize("env,missing", [
    ({}, "ALERTMANAGER_EMAIL_TO"),
    ({**VALID_ENV, "ALERTMANAGER_EMAIL_TO": ""}, "ALERTMANAGER_EMAIL_TO"),
    ({**VALID_ENV, "ALERTMANAGER_SMTP_SMARTHOST": " "}, "ALERTMANAGER_SMTP_SMARTHOST"),
    # not required by the env contract, but Alertmanager refuses an empty sender and would restart for ever
    ({**VALID_ENV, "ALERTMANAGER_EMAIL_FROM": ""}, "ALERTMANAGER_EMAIL_FROM"),
    # Alertmanager drops every mail when it has a login without a password
    ({**VALID_ENV, "ALERTMANAGER_SMTP_USERNAME": "relay-login"}, "ALERTMANAGER_SMTP_PASSWORD"),
    ({**VALID_ENV, "ALERTMANAGER_SMTP_REQUIRE_TLS": "maybe"}, "ALERTMANAGER_SMTP_REQUIRE_TLS"),
    ({**VALID_ENV, "ALERTMANAGER_EMAIL_TO": "ops@example.test\nroute: {}"}, "ALERTMANAGER_EMAIL_TO"),
    # false means no TLS at all: never to a host outside the compose network, never with a login
    *(({**VALID_ENV, "ALERTMANAGER_SMTP_REQUIRE_TLS": "false", "ALERTMANAGER_SMTP_SMARTHOST": host}, "ALERTMANAGER_SMTP_REQUIRE_TLS")
      for host in ("smtp.example.test:587", "192.0.2.10:25", "[2001:db8::1]:25", "3221225994:25", "smtp.example.test.:465")),
    ({**VALID_ENV, "ALERTMANAGER_SMTP_REQUIRE_TLS": "false", "ALERTMANAGER_SMTP_SMARTHOST": "mailpit:1025",
      "ALERTMANAGER_SMTP_USERNAME": "relay-login", "ALERTMANAGER_SMTP_PASSWORD": "synthetic-pw"}, "ALERTMANAGER_SMTP_REQUIRE_TLS"),
], ids=["nothing_set", "empty_recipient", "blank_smarthost", "empty_sender", "login_without_password", "bad_tls_flag", "newline",
        "no_tls_remote_name", "no_tls_ipv4", "no_tls_ipv6", "no_tls_numeric_ip", "no_tls_port_465", "no_tls_with_login"])
def test_render_refuses_missing_recipient(env, missing):
    out = _alertmanager(env, f"RENDER_ONLY=1 {RENDER}; code=$?; test ! -e {CONFIG} || echo rendered; exit $code")
    assert out.returncode == 64 and missing in out.stderr and out.stdout == "", out.stderr

@pytest.mark.integration
@pytest.mark.realinfra
@pytest.mark.parametrize("smarthost,flag,starttls", [
    ("mailpit:1025", "false", False),            # the local sink
    ("localhost:1025", "false", False),
    ("mailpit:1025", "true", True),              # the strict e2e stack: mailpit with a certificate
    # port 465 is TLS from the first byte: Alertmanager would wait for a STARTTLS that never comes and mail nobody
    ("smtp.example.test:465", "true", False),
], ids=["local_sink", "localhost", "local_sink_with_tls", "implicit_tls_465"])
def test_render_sets_starttls_only_where_it_applies(smarthost, flag, starttls):
    env = {**VALID_ENV, "ALERTMANAGER_SMTP_SMARTHOST": smarthost, "ALERTMANAGER_SMTP_REQUIRE_TLS": flag}
    out = _alertmanager(env, f"RENDER_ONLY=1 {RENDER} && amtool check-config {CONFIG} >/dev/null && cat {CONFIG}")
    assert out.returncode == 0, out.stderr
    assert yaml.safe_load(out.stdout)["global"]["smtp_require_tls"] is starttls

@pytest.mark.integration
@pytest.mark.realinfra
def test_the_script_starts_an_alertmanager_that_passes_the_healthcheck():
    check = " ".join(HEALTHCHECK[1:])
    out = _alertmanager(VALID_ENV, f"{check} && exit 3; {RENDER} & for i in $(seq 30); do {check} && exit 0; sleep 1; done; exit 1")
    assert out.returncode == 0, out.stderr

@pytest.mark.integration
@pytest.mark.realinfra
def test_special_characters_survive_and_the_password_stays_in_its_file():
    login, password = r"""re&lay\1|/'"#: x""", r"""synthetic-&\1|'"$(id)`id`-pw"""
    env = {**VALID_ENV, "ALERTMANAGER_SMTP_USERNAME": login, "ALERTMANAGER_SMTP_PASSWORD": password}
    out = _alertmanager(env, f"RENDER_ONLY=1 {RENDER} && amtool check-config {CONFIG} >/dev/null && cat {CONFIG}")
    assert out.returncode == 0, "render or amtool check failed"
    assert password not in out.stdout + out.stderr, "the password leaked out of its file"
    cfg = yaml.safe_load(out.stdout)["global"]
    assert cfg["smtp_auth_username"] == login and "smtp_auth_password" not in cfg
    path = cfg["smtp_auth_password_file"]
    assert path == "/run/alertmanager/smtp_password"
    out = _alertmanager(env, f'RENDER_ONLY=1 {RENDER} && stat -c %a {path} {CONFIG} && test "$(cat {path})" = "$ALERTMANAGER_SMTP_PASSWORD"')
    assert out.returncode == 0 and out.stdout.split() == ["600", "600"]

# --- WS-03.7: the relay password is a file, like every secret (IF-22, MVP-349) -----------------------
PASSWORD_FILE = "/run/alertmanager/given"   # in the tmpfs, written by the test's own shell line
LOGIN = {**VALID_ENV, "ALERTMANAGER_SMTP_USERNAME": "relay-login", "ALERTMANAGER_SMTP_PASSWORD_FILE": PASSWORD_FILE}

def test_fragment_gives_alertmanager_its_password_as_a_file_only():
    am = yaml.safe_load((REPO / "docker-compose.observability.yml").read_text(encoding="utf-8"))["services"]["alertmanager"]
    path = "/run/secrets/ALERTMANAGER_SMTP_PASSWORD"
    assert am["environment"]["ALERTMANAGER_SMTP_PASSWORD_FILE"] == path and "ALERTMANAGER_SMTP_PASSWORD" not in am["environment"]
    assert am["configs"] == [{"source": "ALERTMANAGER_SMTP_PASSWORD", "target": path}]

@pytest.mark.integration
@pytest.mark.realinfra
def test_the_password_file_reaches_the_config_without_its_trailing_newline():
    password = r"""synthetic-&\1|'"$(id)`id`-pw"""
    env = {**LOGIN, "GIVEN": password}
    out = _alertmanager(env, f"printf '%s\\n' \"$GIVEN\" >{PASSWORD_FILE}; RENDER_ONLY=1 {RENDER} && "
                             f"amtool check-config {CONFIG} >/dev/null && printf %s \"$GIVEN\" | cmp - /run/alertmanager/smtp_password && cat {CONFIG}")
    assert out.returncode == 0, "render or amtool check failed"
    assert password not in out.stdout + out.stderr, "the password leaked out of its file"
    assert yaml.safe_load(out.stdout)["global"]["smtp_auth_username"] == "relay-login"

@pytest.mark.integration
@pytest.mark.realinfra
def test_an_empty_password_file_means_no_login():
    env = {**VALID_ENV, "ALERTMANAGER_SMTP_PASSWORD_FILE": PASSWORD_FILE}
    out = _alertmanager(env, f"printf '\\n' >{PASSWORD_FILE}; RENDER_ONLY=1 {RENDER} && cat {CONFIG}")
    assert out.returncode == 0, out.stderr
    assert [k for k in yaml.safe_load(out.stdout)["global"] if k.startswith("smtp_auth")] == []

@pytest.mark.integration
@pytest.mark.realinfra
@pytest.mark.parametrize("env,prepare,named", [
    (LOGIN, "true", "ALERTMANAGER_SMTP_PASSWORD_FILE"),                                                  # no such file
    (LOGIN, f"mkdir {PASSWORD_FILE}", "ALERTMANAGER_SMTP_PASSWORD_FILE"),
    (LOGIN, f"echo synthetic-pw >{PASSWORD_FILE}; chmod 000 {PASSWORD_FILE}", "ALERTMANAGER_SMTP_PASSWORD_FILE"),
    (LOGIN, f": >{PASSWORD_FILE}", "ALERTMANAGER_SMTP_PASSWORD"),                                        # a login needs one
    (LOGIN, f"printf 'synthetic-pw\\nsmtp_from: x\\n' >{PASSWORD_FILE}", "ALERTMANAGER_SMTP_PASSWORD"),   # a second line
    ({**LOGIN, "ALERTMANAGER_SMTP_PASSWORD": "synthetic-pw"}, f"echo synthetic-pw >{PASSWORD_FILE}", "ALERTMANAGER_SMTP_PASSWORD_FILE"),
], ids=["missing", "directory", "unreadable", "empty_with_login", "second_line", "both_set"])
def test_a_password_file_that_cannot_be_used_stops_the_start(env, prepare, named):
    out = _alertmanager(env, f"{prepare}; RENDER_ONLY=1 {RENDER}; code=$?; test ! -e {CONFIG} || echo rendered; exit $code")
    assert out.returncode == 64 and named in out.stderr and out.stdout == "", out.stderr
    assert "synthetic-pw" not in out.stderr

@pytest.mark.integration
@pytest.mark.realinfra
def test_a_login_without_a_password_names_the_file_the_value_belongs_in():
    # strict ignores ALERTMANAGER_SMTP_PASSWORD in the env file, so "must be set" alone sends the operator back there
    out = _alertmanager(LOGIN, f": >{PASSWORD_FILE}; RENDER_ONLY=1 {RENDER}")
    assert out.returncode == 64 and "the file ALERTMANAGER_SMTP_PASSWORD in SOLACE_SECRETS_DIR" in out.stderr, out.stderr

# --- WS-03.F4: a relay setting under which no mail would ever leave is refused -------------------------------------

@pytest.mark.integration
@pytest.mark.realinfra
@pytest.mark.parametrize("smarthost", ["smtp.example.test:2465", "[2001:db8::1]:2465", "smtp.example.test:02465",
                                       "smtp.example.test:0465", "smtp.example.test:465 ", "smtp.example.test",
                                       "smtp.example.test:65536", "smtp.example.test:99999", "smtp.example.test:58777777777777777777777"],
                         ids=["2465", "ipv6-2465", "zero-2465", "zero-465", "space-465", "no-port", "65536", "99999", "long-port"])
def test_render_refuses_a_relay_port_alertmanager_cannot_mail_through(smarthost):
    """Alertmanager speaks implicit TLS on the port "465" only, so on 2465 it waits for a greeting that never comes."""
    out = _alertmanager({**VALID_ENV, "ALERTMANAGER_SMTP_SMARTHOST": smarthost},
                        f"RENDER_ONLY=1 {RENDER}; code=$?; ls /run/alertmanager; exit $code")
    assert out.returncode == 64, out.stdout + out.stderr
    assert "ALERTMANAGER_SMTP_SMARTHOST" in out.stderr and out.stdout == ""   # named, and nothing was rendered
    assert "example.test" not in out.stderr and "2001:db8" not in out.stderr


@pytest.mark.integration
@pytest.mark.realinfra
@pytest.mark.parametrize(("port", "starttls"), [("587", True), ("2587", True), ("25", True), ("465", False)])
def test_render_keeps_the_ports_alertmanager_can_mail_through(port, starttls):
    out = _alertmanager({**VALID_ENV, "ALERTMANAGER_SMTP_SMARTHOST": f"smtp.example.test:{port}"},
                        f"RENDER_ONLY=1 {RENDER} && cat {CONFIG}")
    assert out.returncode == 0, out.stderr
    assert yaml.safe_load(out.stdout)["global"]["smtp_require_tls"] is starttls


@pytest.mark.integration
@pytest.mark.realinfra
@pytest.mark.parametrize("host", ["", " ", " relay.test", "relay.test ", "relay .test", "[]", "[ ]", "relay..test", ".relay.test",
                                  "ops@relay.test", "relay.test/x", "relay.test,b.test", "'relay.test'",
                                  "smtp://relay.test", "relay.test:25", "2001:db8::1", "[2001:db8::1", "[2001:db8::1]x"])
def test_render_refuses_a_relay_host_that_no_mail_can_reach(host):
    """Alertmanager turned healthy with most of them, and only its log said that no mail had left."""
    out = _alertmanager({**VALID_ENV, "ALERTMANAGER_SMTP_SMARTHOST": f"{host}:587"},
                        f"RENDER_ONLY=1 {RENDER}; code=$?; ls /run/alertmanager; exit $code")
    assert out.returncode == 64, out.stdout + out.stderr
    assert "ALERTMANAGER_SMTP_SMARTHOST must be host:port" in out.stderr and out.stdout == ""
    assert "relay" not in out.stderr and "2001:db8" not in out.stderr


@pytest.mark.integration
@pytest.mark.realinfra
@pytest.mark.parametrize("smarthost", ["email-smtp.us-east-1.amazonaws.com:587", "relay.test.:587", "relay_1:1025", "192.0.2.10:25",
                                       "[2001:db8::1]:587", "[fe80::1%eth0]:587", "relay.test:65535"])
def test_render_keeps_every_relay_address_that_can_work(smarthost):
    out = _alertmanager({**VALID_ENV, "ALERTMANAGER_SMTP_SMARTHOST": smarthost},
                        f"RENDER_ONLY=1 {RENDER} && amtool check-config {CONFIG} >/dev/null && cat {CONFIG}")
    assert out.returncode == 0, out.stderr
    assert yaml.safe_load(out.stdout)["global"]["smtp_smarthost"] == smarthost


@pytest.mark.integration
@pytest.mark.realinfra
@pytest.mark.parametrize("value", [
    "ops", "ops@", "@example.test", "Ops ops.example.test",
    "ops@example.test; second@example.test", "ops@example.test;", "ops@example.test second@example.test",
    "Ops ops@example.test", "Ops (prod): <ops@example.test>", "Ops (prod: eu) <ops@example.test>", "Ops <ops@example.test",
    "Ops <ops>", "<ops@example.test> Ops", "ops@example.test>", '"Ops <ops@example.test>', '"ops@example.test"',
    "'ops@example.test'", "ops@@example.test", "ops.@example.test", "ops@example..test", "ops@example.test.",
    "ops@example.test, Night", "mailto:ops@example.test", "{{ .Ops }} <ops@example.test>",
    '"{{ .Ops }}" <ops@example.test>', "=?koi8-r?q?Ops?= <ops@example.test>", "ops@ex\u00e4mple.test", "ops@example.test\u00a0"])
@pytest.mark.parametrize("name", ["ALERTMANAGER_EMAIL_TO", "ALERTMANAGER_EMAIL_FROM"])
def test_render_refuses_a_value_that_holds_no_mail_address(name, value):
    """Alertmanager reads the addresses only when it sends, so it was healthy and dropped every mail."""
    out = _alertmanager({**VALID_ENV, name: value}, f"RENDER_ONLY=1 {RENDER}; code=$?; ls /run/alertmanager; exit $code")
    assert out.returncode == 64, out.stdout + out.stderr
    assert f"{name} must hold a mail address" in out.stderr and out.stdout == ""
    assert "example.test" not in out.stderr and "Ops" not in out.stderr


@pytest.mark.integration
@pytest.mark.realinfra
@pytest.mark.parametrize("value", [
    "S\u00f8lace & Co | #1 <ops@example.test>", '"Ops Z\u00fcrich" <ops@example.test>', "ops@example.test (n\u00f6te)",
    "Ops (n\u00f6te) EU <ops@example.test>", "Ops\u00a0EU <ops@example.test>", "Ops \u2013 EU <ops@example.test>",
    "\u904b\u7528 <ops@example.test>", "Ops \U0001f6a8 <ops@example.test>"],
    ids=["name", "quoted", "note", "note-in-name", "no-break-space", "dash", "cjk", "astral"])
@pytest.mark.parametrize("name", ["ALERTMANAGER_EMAIL_TO", "ALERTMANAGER_EMAIL_FROM"])
def test_render_refuses_a_name_or_note_that_is_not_plain_ascii(name, value):
    """Alertmanager encodes the whole header then, address included, and a relay can refuse a mail without an address."""
    out = _alertmanager({**VALID_ENV, name: value}, f"RENDER_ONLY=1 {RENDER}; code=$?; ls /run/alertmanager; exit $code")
    assert out.returncode == 64, out.stdout + out.stderr
    assert name in out.stderr and "plain ASCII" in out.stderr and out.stdout == ""
    assert "example.test" not in out.stderr and "Ops" not in out.stderr


@pytest.mark.integration
@pytest.mark.realinfra
def test_render_refuses_one_recipient_of_several_that_is_not_plain_ascii():
    out = _alertmanager({**VALID_ENV, "ALERTMANAGER_EMAIL_TO": "ops@example.test, Z\u00fcrich <second@example.test>"},
                        f"RENDER_ONLY=1 {RENDER}; code=$?; ls /run/alertmanager; exit $code")
    assert out.returncode == 64 and "plain ASCII" in out.stderr and out.stdout == "", out.stdout + out.stderr


@pytest.mark.integration
@pytest.mark.realinfra
@pytest.mark.parametrize("value", ["a@example.test, b@example.test", "Solace <a@example.test>, b@example.test"])
def test_render_refuses_two_senders(value):
    """Alertmanager wants exactly one ``from`` address, and says so only when it sends."""
    out = _alertmanager({**VALID_ENV, "ALERTMANAGER_EMAIL_FROM": value},
                        f"RENDER_ONLY=1 {RENDER}; code=$?; ls /run/alertmanager; exit $code")
    assert out.returncode == 64, out.stdout + out.stderr
    assert "ALERTMANAGER_EMAIL_FROM must hold a mail address" in out.stderr and out.stdout == ""


@pytest.mark.integration
@pytest.mark.realinfra
@pytest.mark.parametrize(("sender", "recipients"), [
    ("Solace <alerts@example.test>", "Ops <ops@example.test>, second@example.test"),
    ("Solace Alerts <alerts@example.test>", "ops@example.test,second@example.test"),
    ("<alerts@example.test>", " Dr. J. Doe-Smith <o.ps+night@ops_1.example.test> , O'Neil <o'neil@example.test>, ops@localhost,"),
    ('"Solace; (prod), \\"eu\\"" <alerts@example.test>', '"Ops: night, day" <ops@example.test>, "" <second@example.test>'),
    ("Solace & Co | #1 <alerts@example.test>", "ops@example.test , , second@example.test"),
    ("Solace (prod) <alerts@example.test>", "ops@example.test (night), Ops (prod) EU <second@example.test>"),
], ids=["named", "plain", "atoms", "quoted", "special", "comment"])
def test_render_keeps_a_named_sender_and_a_list_of_recipients(sender, recipients):
    env = {**VALID_ENV, "ALERTMANAGER_EMAIL_FROM": sender, "ALERTMANAGER_EMAIL_TO": recipients}
    out = _alertmanager(env, f"RENDER_ONLY=1 {RENDER} && cat {CONFIG}")
    assert out.returncode == 0, out.stderr
    cfg = yaml.safe_load(out.stdout)
    assert cfg["global"]["smtp_from"] == env["ALERTMANAGER_EMAIL_FROM"]
    assert cfg["receivers"][0]["email_configs"][0]["to"] == env["ALERTMANAGER_EMAIL_TO"]


def test_the_alerting_runbook_says_that_port_2465_is_refused():
    text = (REPO / "docs/runbooks/alerting.md").read_text(encoding="utf-8")
    row = next(line for line in text.splitlines() if line.startswith("| `ALERTMANAGER_SMTP_SMARTHOST`"))
    assert "2465" in row and "587" in row and "465" in row and "refuse" in row


def test_the_alerting_runbook_says_that_mail_names_must_be_plain_ascii():
    text = (REPO / "docs/runbooks/alerting.md").read_text(encoding="utf-8")
    for name in ("ALERTMANAGER_EMAIL_TO", "ALERTMANAGER_EMAIL_FROM"):
        row = next(line for line in text.splitlines() if line.startswith(f"| `{name}`"))
        assert "plain ASCII" in row, name
