"""MVP-114: container logs are shipped off the json-file driver with retention, through the restricted proxy.

The log alerts (Loki ruler) are here too: nothing else watches the CRITICAL lines that no metric counts. The real tests at
the end run Docker's socket proxy, Alloy, Loki and Alertmanager in a compose project of their own, with stand-ins that
print synthetic log lines."""
import ast
import json
import os
import re
import secrets
import subprocess
import time
import urllib.parse
import urllib.request
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path

import pytest
import yaml

from deploy.env.registry import APP_SERVICES
from solace_testing.realinfra import load_compose_yaml

REPO = Path(__file__).resolve().parents[2]
FRAGMENT = "docker-compose.observability.yml"
LOKI_DIR = REPO / "infrastructure/grafana/loki"
ALLOY_CONFIG = REPO / "infrastructure/grafana/alloy/config.alloy"
LOG_RULES = LOKI_DIR / "rules/solace.yml"
LOKI_E2E = "infrastructure/test/compose/loki-e2e.yml"
LOKI_IMAGE = "grafana/loki:3.1.1@sha256:e689cc634841c937de4d7ea6157f17e29cf257d6a320f1c293ab18d46cfea986"
ALLOY_IMAGE = "grafana/alloy:v1.4.2@sha256:625174f60ee3287a4ec9de7e818805f117376f1375169bc73482b41540697376"
# a shell to print synthetic lines with (the image of the autoheal service, so nothing more is pulled)
EMITTER_IMAGE = "willfarrell/autoheal:1.2.0@sha256:31f580ef0279eaced5b38d631b08c474d70d8403c1c2fdd6ddcf2e879d5f3f7c"
# whose lines are kept: not the database, the broker or the edge (statement text, one-time tokens in query strings)
SHIPPED = set(APP_SERVICES) | {"migrate", "alertmanager"}

RETRY = "(orchestrator|therapy|diagnosis)_crisis_publish_retry_"
# alert -> (what matches the event field, on the crisis path)
LOG_ALERTS = {
    "CrisisRecordLost": ("safety_crisis_record_lost", True),
    "CrisisRecordRetryFull": ("safety_crisis_record_retry_full", True),
    "CrisisPublishRetryAbandoned": (RETRY + "abandoned", True),
    "CrisisPublishRetryFull": (RETRY + "full", True),
    "CrisisScreenFailed": ("crisis_screen_failed", True),
    "CrisisPublishRetryBroken": (RETRY + "error", True),
    "CrisisEventNotPublished": ("orchestrator_crisis_event_(not_published|build_failed)", True),
    "CrisisWatchNotKept": ("(therapy_crisis_not_kept|therapy_user_risk_not_kept|orchestrator_risk_not_reported)", True),
    "RefusedMessageNotScreened": ("(chat|rate_limit)_refused_message_not_screened", True),
    "RefusedMessageNotPaged": ("orchestrator_refused_message_(not_paged|screen_failed)", True),
    "RefusedMessagesLeftAtStop": ("chat_refused_messages_left_at_stop", True),
    "UserPiiUnreadable": ("user_pii_unreadable", True),
    "CareTeamPatientUnreadable": ("care_team_patient_unreadable", True),
    "ErasedAccountSessionsNotRevoked": ("erased_account_sessions_not_revoked", False),
    "KafkaRetentionNotShortened": ("kafka_topic_retention_not_shortened", False),
    "ConsentClaimUnavailable": ("consent_claim_unavailable", False),
    # WS-04.F6: the data of an erased user that is still there, and nobody hears of it (D-24)
    "ErasureNotConfirmed": ("erasure_not_confirmed", False),
    "ErasureRepeatFailing": ("erasure_repeat_(failed|pass_failed)", False),
}


# The CRITICAL events without a log alert, each with the alert that fires for it all the same (None: nothing is lost that
# somebody has to look after now) and the reason (WS-11.F5). A `*` stands for what the code fills in.
NO_LOG_ALERT = {
    # a page or a record that is tried again, and ends in a line that is alerted when it is lost
    "orchestrator_crisis_event_publish_failed": ("CrisisEventPublishFailures", "goes to the retrier"),
    "therapy_crisis_event_publish_failed": ("CrisisEventPublishFailures", "goes to the retrier; one that cannot be built is counted too"),
    "diagnosis_crisis_event_publish_failed": ("CrisisEventPublishFailures", "goes to the retrier; one that cannot be built is counted too"),
    "orchestrator_crisis_publish_task_failed": ("CrisisPublishRetryAbandoned", "the event goes to the retrier, which ends in _full or _abandoned"),
    "safety_crisis_record_failed": ("CrisisEventPublishFailures", "is tried again, and ends in _lost or _retry_full"),
    "safety_manual_escalation_failed": ("CrisisEventPublishFailures", "counted there, and the caller gets a 503 that says so"),
    "dead_letter_write_failed_not_committing": ("CrisisConsumerStalled", "nothing is committed: the message is read again, and the lag stays"),
    "event_dead_lettered": ("DLQUnresolved", "stored"),
    "risk_alert_undeliverable": ("MonitoringAlertDeliveryFailed", "every failed attempt is counted there, and the summary stays owed"),
    # no page: the event that puts an ELEVATED check into the monitoring summary (WS-06.F10). Step 6 of the runbook names it.
    "safety_assessment_publish_retry_abandoned": ("CrisisEventPublishFailures", "every failed attempt is counted there"),
    "safety_assessment_publish_retry_full": ("CrisisEventPublishFailures", "it holds what failed, and each failure is counted there"),
    "safety_assessment_publish_retry_error": (None, "not written: safety-service starts the attempts itself, and nothing is dropped"),
    # the page goes out
    "orchestrator_safety_flags_unreadable": (None, "the level is still the highest that was found, with its categories, and pages"),
    "safety_crisis_correlation_reused": (None, "the crisis is stored and paged under an id of its own"),
    "escalation_reason_not_encrypted": (None, "the reason repeats codes that are stored in clear; record and page go on"),
    "session_persist_failed": (None, "the page went out before, and the next turn stores the session again"),
    # not on the way from a message to a clinician
    "audit_write_failed": ("AuditWriteFailures", "counted"),
    "audit_unconfigured": ("AuditWriteFailures", "counted"),
    "audit_chain_verify_failed": ("AuditChainVerifyFailed", "a gauge"),
    "audit_hmac_key_empty": (None, "a setting of a development start; strict does not start"),
    "environment_consistency_violation": ("ServiceNotReady", "the service does not start"),
    "production_security_validation_failed": ("ServiceNotReady", "the service does not start"),
    "insecure_production_secrets": (None, "config-service, which is not deployed (D-19)"),
}


# what LogPipelineDown counts, and which of the two exports it
PIPELINE_METRICS = {"prometheus_sd_refresh_failures_total": "alloy", "loki_write_dropped_entries_total": "alloy",
                    "loki_write_batch_retries_total": "alloy", "loki_prometheus_rule_evaluation_failures_total": "loki",
                    "loki_ingester_wal_disk_full_failures_total": "loki",
                    "loki_ingester_chunks_flush_failures_total": "loki"}


def _fragment():
    return load_compose_yaml((REPO / FRAGMENT).read_text(encoding="utf-8"))


def _loki():
    return yaml.safe_load((LOKI_DIR / "loki-config.yml").read_text(encoding="utf-8"))


def _alloy():
    """The Alloy config without its comments."""
    return "\n".join(line.split("//")[0] if line.lstrip().startswith("//") else line
                     for line in ALLOY_CONFIG.read_text(encoding="utf-8").splitlines())


def _log_rules():
    return [r for g in yaml.safe_load(LOG_RULES.read_text(encoding="utf-8"))["groups"] for r in g["rules"]]


# --- Loki -----------------------------------------------------------------------------------------------------------

def test_loki_retains_31_days():
    cfg = _loki()
    assert cfg["limits_config"]["retention_period"] == "744h" and cfg["compactor"]["retention_enabled"] is True
    assert cfg["compactor"]["delete_request_store"] == "filesystem"


def test_loki_keeps_no_other_label_deletes_on_no_request_and_reports_to_nobody():
    cfg = _loki()
    # Loki 3 adds a service_name label of its own unless told not to
    assert cfg["limits_config"]["discover_service_name"] == []
    # whoever reaches the port could otherwise delete lines, the evidence of an incident
    assert cfg["limits_config"]["deletion_mode"] == "disabled"
    assert cfg["analytics"]["reporting_enabled"] is False
    assert cfg["ruler"]["enable_api"] is False
    assert cfg["ruler"]["alertmanager_url"] == "http://alertmanager:9093"


# --- Alloy ----------------------------------------------------------------------------------------------------------

def test_alloy_uses_the_proxy_and_promotes_no_payload_labels():
    alloy = ALLOY_CONFIG.read_text(encoding="utf-8")
    assert 'host = "tcp://docker-socket-proxy:2375"' in alloy and "docker.sock" not in alloy
    assert not re.search(r"(user_id|email|session_id|message)\s*=", alloy)
    # nothing reads the content of a line: no field of it can become a label
    assert "loki.process" not in alloy and "stage." not in alloy
    assert set(re.findall(r'target_label\s*=\s*"(\w+)"', alloy)) == {"service", "container"}
    assert 'url = "http://loki:3100/loki/api/v1/push"' in alloy


def test_alloy_never_gives_up_on_a_line():
    """With a limit, a batch that Loki does not take in time is gone: Alloy has read past it and never reads it again."""
    (endpoint,) = re.findall(r"endpoint \{(.*?)\n\t\}", _alloy(), re.S)
    assert dict(re.findall(r'(max_backoff_\w+)\s*=\s*"?(\w+)"?', endpoint)) == {
        "max_backoff_retries": "0", "max_backoff_period": "30s"}   # 0: without end


def test_alloy_ships_only_the_allowed_services_of_its_own_project():
    alloy = _alloy()
    assert alloy.count('env("SOLACE_COMPOSE_PROJECT")') >= 2    # asked of Docker, and kept by the relabel rule
    (allowed,) = (m for m in re.findall(r'regex\s*=\s*"([^"]+)"', alloy) if "safety-service" in m)
    assert set(allowed.split("|")) == SHIPPED
    env = _fragment()["services"]["alloy"]["environment"]
    assert env == {"SOLACE_COMPOSE_PROJECT": "${COMPOSE_PROJECT_NAME:?set by docker compose}"}


# --- the fragment ---------------------------------------------------------------------------------------------------

def test_fragment_wires_loki_and_alloy():
    frag = _fragment()
    assert {"loki", "alloy"} <= set(frag["services"]) and {"loki_data", "alloy_data"} <= set(frag["volumes"])
    loki, alloy = frag["services"]["loki"], frag["services"]["alloy"]
    assert not any("docker.sock" in v for v in alloy.get("volumes", []))
    assert loki["image"] == LOKI_IMAGE and alloy["image"] == ALLOY_IMAGE
    assert loki["networks"] == ["logs"] and set(alloy["networks"]) == {"logs", "socketproxy"}
    assert frag["networks"]["logs"] == {"internal": True}
    # no login on either: nothing is published
    assert "ports" not in loki and "ports" not in alloy
    assert "./infrastructure/grafana/loki/loki-config.yml:/etc/loki/loki-config.yml:ro" in loki["volumes"]
    assert "./infrastructure/grafana/loki/rules:/etc/loki/rules/fake:ro" in loki["volumes"]   # the single tenant
    assert "loki_data:/loki" in loki["volumes"] and "alloy_data:/var/lib/alloy/data" in alloy["volumes"]
    assert "--disable-reporting" in alloy["command"]


@pytest.mark.parametrize("name", ["loki", "alloy"])
def test_both_are_confined(name):
    svc = _fragment()["services"][name]
    assert svc["cap_drop"] == ["ALL"] and "cap_add" not in svc and "privileged" not in svc
    assert svc["security_opt"] == ["no-new-privileges:true"] and svc["read_only"] is True
    assert svc["pids_limit"] == svc["deploy"]["resources"]["limits"]["pids"]
    assert svc["user"].split(":")[0] not in ("0", "root")
    assert svc["restart"] == "unless-stopped" and svc["logging"]["options"]["max-file"] == "3"


def test_the_log_pipeline_outlives_the_app_services_and_never_holds_up_their_start():
    """A service writes its last crisis lines while it stops. Compose stops what depends on something first."""
    services = _fragment()["services"]
    for name in APP_SERVICES:
        assert services[name] == {"depends_on": {"alloy": {"condition": "service_started", "required": False}}}, name
    assert services["alloy"]["depends_on"] == {"loki": {"condition": "service_started"},
                                               "docker-socket-proxy": {"condition": "service_started"}}


def test_grafana_has_the_loki_datasource():
    doc = yaml.safe_load((REPO / "infrastructure/grafana/provisioning/datasources/loki.yml").read_text(encoding="utf-8"))
    (source,) = doc["datasources"]
    assert (source["type"], source["url"], source["editable"]) == ("loki", "http://loki:3100", False)
    assert source.get("isDefault") is not True


def test_the_e2e_fragment_publishes_loki_on_loopback_only():
    doc = load_compose_yaml((REPO / "infrastructure/test/compose/loki-e2e.yml").read_text(encoding="utf-8"))
    # a network of its own: Docker publishes no port of a container that is on internal networks only
    assert doc == {"services": {"loki": {"ports": ["127.0.0.1::3100"], "networks": ["loki_e2e"]}},
                   "networks": {"loki_e2e": None}}


# --- the log alerts -------------------------------------------------------------------------------------------------

def test_every_log_alert_exists_in_two_parts_and_matches_the_event_field_only():
    held = {r["alert"]: r for r in _log_rules() if "failing" not in r["labels"]}
    now = {r["alert"]: r for r in _log_rules() if r["labels"].get("failing") == "now"}
    assert set(held) == set(LOG_ALERTS) and set(now) == set(LOG_ALERTS)
    assert len(_log_rules()) == 2 * len(LOG_ALERTS)
    for alert, (event, crisis) in LOG_ALERTS.items():
        rule, twin = held[alert], now[alert]
        labels = {"severity": "page", "path": "crisis"} if crisis else {"severity": "page"}
        assert rule["labels"] == labels and twin["labels"] == {**labels, "failing": "now"}, alert
        operator = "=~" if "(" in event else "="
        for expr in (rule["expr"], twin["expr"]):
            # the parsed field, so that a request id or a path with an event name in it pages nobody
            assert f'| json | event{operator}"{event}"' in expr, alert
            # `json` makes a label of every field: only the aggregation keeps a user id out of the mail
            assert expr.startswith("sum by (service) (count_over_time("), alert
        if alert == "ConsentClaimUnavailable":
            # the twin needs the same number of lines (WS-13.F9): one passing fault mails nobody through either of them
            assert "[10m])) > 5" in rule["expr"]
            assert twin["expr"] == f'{rule["expr"]} and {rule["expr"].replace("[10m])) > 5", "[5m])) > 0")}'
        elif alert == "ErasureNotConfirmed":
            # a pass writes the line every 5 minutes: with [5m] the twin would come and go, and mail each time
            assert "[1h])) > 0" in rule["expr"] and twin["expr"] == rule["expr"].replace("[1h]", "[15m]")
        elif alert == "ErasureRepeatFailing":
            # one fault passes, because the next pass tries again: three of them do not
            assert "[1h])) > 2" in rule["expr"]
            assert twin["expr"] == f'{rule["expr"]} and {rule["expr"].replace("[1h])) > 2", "[15m])) > 0")}'
        else:
            # an hour, so that a line that was shipped late, or a restart of Loki, loses no alert
            assert "[1h])) > 0" in rule["expr"] and twin["expr"] == rule["expr"].replace("[1h]", "[5m]"), alert


def test_the_fragment_says_which_command_keeps_the_order():
    """WS-13.F9: `up --force-recreate` stops alloy, loki and the database before the services: the comment must not hide it."""
    text = (REPO / FRAGMENT).read_text(encoding="utf-8")
    comment = " ".join(text.split("\n  user-service: &shipped", 1)[0].rsplit("\n\n", 1)[1].replace("#", " ").split())
    assert "`stop` and `down`" in comment and "`up --force-recreate`" in comment
    assert "docs/runbooks/deploy.md" in comment


def test_log_alert_annotations_carry_no_log_line_and_have_a_runbook_section():
    doc = (REPO / "docs/runbooks/alerting.md").read_text(encoding="utf-8")
    for rule in _log_rules():
        text = yaml.safe_dump(rule["annotations"], width=10_000)
        assert set(re.findall(r"\$labels\.(\w+)", text)) <= {"service"} and "$value" not in text, rule["alert"]
        assert rule["annotations"]["runbook_url"] == f"docs/runbooks/alerting.md#{rule['alert'].lower()}"
        assert f"\n## {rule['alert']}\n" in doc, rule["alert"]


def _code():
    return "\n".join(p.read_text(encoding="utf-8") for root in ("services", "src") for p in (REPO / root).rglob("*.py")
                     if "tests" not in p.parts)


def test_every_watched_event_is_logged_by_the_code():
    """A renamed log line would silence its alert for ever."""
    code = _code()
    for alert, (event, _) in LOG_ALERTS.items():
        for name in _names(event) if not event.startswith(RETRY) else ():
            assert re.search(rf'log(?:ger)?\.(?:critical|error|warning)\(\s*"{name}"', code), alert
    prefixes = set(re.findall(r'log_prefix="(\w+)"', code))
    # safety_assessment keeps notices for the monitoring summary only, see NO_LOG_ALERT (WS-06.F10)
    assert prefixes == {"orchestrator_crisis", "therapy_crisis", "diagnosis_crisis", "safety_assessment"}
    for suffix in ("abandoned", "full", "error"):
        assert f'f"{{self._log_prefix}}_publish_retry_{suffix}"' in code
    for name in ("orchestrator", "therapy", "diagnosis"):
        assert re.fullmatch(RETRY + "full", f"{name}_crisis_publish_retry_full")


def _event_of(call):
    """The event name of a log call, with a `*` for each part that is filled in."""
    first = call.args[0]
    if isinstance(first, ast.JoinedStr):
        return "".join(part.value if isinstance(part, ast.Constant) else "*" for part in first.values)
    assert isinstance(first, ast.Constant), f"write the event name of a critical line out: {ast.unparse(call)[:120]}"
    return first.value


CRITICAL = ("critical", "fatal")
# A readiness check and its result have an attribute `critical` too. It is read there, and never called.
READINESS = {"result", "entry", "c"}


def _critical_attributes(node):
    """Each `.critical` in ``node``, whatever it is an attribute of: a logger can have any name, or come from a call."""
    return [part for part in ast.walk(node) if isinstance(part, ast.Attribute) and part.attr in CRITICAL
            and isinstance(part.ctx, ast.Load) and ast.unparse(part.value) not in READINESS]


def _critical_by_level(call):
    """Whether ``call`` is `getattr(logger, "critical")` or `logger.log(logging.CRITICAL, ...)`."""
    words = [part.value for part in call.args if isinstance(part, ast.Constant)]
    if isinstance(call.func, ast.Name):
        return call.func.id == "getattr" and bool({*words} & {*CRITICAL})
    return isinstance(call.func, ast.Attribute) and call.func.attr in ("log", "alog") and bool(call.args) and (
        words[:1] == [50] or ast.unparse(call.args[0]) in ("logging.CRITICAL", "logging.FATAL", "CRITICAL", "FATAL"))


def _critical_events(source):
    """
    The event of every line that ``source`` writes at CRITICAL: `<any logger>.critical(...)`, `(logger.critical if x else
    logger.error)(...)`, and `log = logger.critical if x else ...` with a call of `log` in the same function.
    """
    tree = ast.parse(source)
    every = [n for n in ast.walk(tree) if isinstance(n, ast.Call)]
    calls = [n for n in every if _critical_attributes(n.func) or isinstance(n.func, ast.Attribute) and n.func.attr in CRITICAL]
    seen = [n.func for n in calls]
    for scope in (n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef | ast.AsyncFunctionDef)):
        named = [n for n in ast.walk(scope) if isinstance(n, ast.Assign) and isinstance(n.targets[0], ast.Name)
                 and not isinstance(n.value, ast.Call) and _critical_attributes(n.value)]
        names = {n.targets[0].id for n in named}
        calls += [n for n in ast.walk(scope) if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id in names]
        seen += [n.value for n in named]
    unseen = {id(n) for n in _critical_attributes(tree)} - {id(part) for found in seen for part in ast.walk(found)}
    unseen |= {id(n) for n in every if _critical_by_level(n)}
    assert not unseen, "a use of .critical that this search does not know: teach it, or no alert is asked for"
    return {_event_of(call) for call in calls}


def _all_critical_events():
    events = set()
    for path in (p for root in ("services", "src", "infrastructure") for p in (REPO / root).rglob("*.py")
                 if "tests" not in p.parts):
        source = path.read_text(encoding="utf-8")
        if re.search(r"critical|fatal|\ba?log\(", source, re.I):
            events |= _critical_events(source)
    # The retrier has one name for each service that pages.
    prefixes = set(re.findall(r'log_prefix="(\w+)"', _code()))
    return {event.replace("*", prefix, 1) for event in events for prefix in (prefixes if "*" in event else ("",))}


def test_the_search_for_critical_lines_sees_every_way_to_write_one():
    source = """
def a(log, x):
    logger.critical("one", y=1)
    (logger.critical if x else logger.error)("two")
    logger.critical(f"{x}_three")
async def b(x):
    write = logger.critical if x else logger.warning
    write("four", z=1)
    logger.error("five")
    logger.bind(turn_id=x).critical("six")
    structlog.get_logger().critical("seven")
    bound = structlog.get_logger("a").bind(turn_id=x)
    bound.critical("eight")
    get_logger(__name__).bind(y=x).fatal("nine")
    log = logger.bind(y=x).critical if x else bound.error
    log("ten")
    result.critical("eleven")
    return [r for r in x if result.critical and entry.critical]
"""
    assert _critical_events(source) == {"one", "two", "*_three", "four", "six", "seven", "eight", "nine", "ten", "eleven"}
    for other in ("write(logger.critical)", "write(logger.bind(x=1).critical)", "write(bound.critical)",
                  "getattr(logger, 'critical')('a')", "logger.log(logging.CRITICAL, 'a')", "bound.log(50, 'a')"):
        with pytest.raises(AssertionError, match="teach it"):
            _critical_events(other)
    with pytest.raises(AssertionError, match="write the event name"):
        _critical_events("logger.critical(name)")


def test_every_critical_line_has_an_alert_or_a_reason():
    """
    A CRITICAL line that nobody is mailed for is not read. This fails for a new one: give it a rule in LOG_ALERTS, or say in
    NO_LOG_ALERT which alert fires for the same event, or why nothing is lost.
    """
    events, alerted = _all_critical_events(), _alerted_events()
    assert len(events) > 20   # so the search works
    assert events - alerted - set(NO_LOG_ALERT) == set()
    # and no entry that nothing writes any more, or that has a rule by now
    assert set(NO_LOG_ALERT) - events == set() and set(NO_LOG_ALERT) & alerted == set()


def test_the_alert_that_a_reason_names_exists():
    doc = yaml.safe_load((REPO / "infrastructure/prometheus/rules/solace.yml").read_text(encoding="utf-8"))
    known = {r["alert"] for g in doc["groups"] for r in g["rules"]} | set(LOG_ALERTS)
    assert {alert for alert, _ in NO_LOG_ALERT.values() if alert} <= known
    assert all(reason for _, reason in NO_LOG_ALERT.values())


def _dict_keys(tree, name):
    """The keys of the dict that the function ``name`` returns, or that the variable ``name`` holds."""
    found = [node.value for node in ast.walk(tree) if isinstance(node, ast.Assign) and ast.unparse(node.targets[0]) == name]
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == name:
            found += [part.value for part in ast.walk(node) if isinstance(part, ast.Return)]
    (value,) = found
    return {key.value for key in value.keys}


def _names(matcher):
    """The events that a matcher of LOG_ALERTS stands for, with the alternatives of a group written out."""
    group = re.fullmatch(r"(\w*)\(([\w|]+)\)(\w*)", matcher)
    return [group[1] + part + group[3] for part in group[2].split("|")] if group else [matcher]


def _logged_fields(event):
    """The fields of every line that the code writes for ``event``, one set for each place that writes one."""
    if "(" in event:
        return [fields for name in _names(event) for fields in _logged_fields(name)]
    places = []
    for path in (p for root in ("services", "src") for p in (REPO / root).rglob("*.py") if "tests" not in p.parts):
        source = path.read_text(encoding="utf-8")
        if event not in source:
            continue
        tree = ast.parse(source)
        for call in (n for n in ast.walk(tree) if isinstance(n, ast.Call) and n.args):
            if ast.unparse(call.func).startswith("logger.") and event in ast.unparse(call.args[0]):
                fields = set()
                for word in call.keywords:
                    splat = word.value.func if isinstance(word.value, ast.Call) else word.value
                    fields |= {word.arg} if word.arg else _dict_keys(tree, ast.unparse(splat))
                places.append(fields)
    assert places, event
    return places


@pytest.mark.parametrize("alert", LOG_ALERTS)
def test_the_runbook_promises_only_what_the_line_of_the_alert_holds(alert):
    """The responder has to get from the line to a person: a field that is not there costs them time."""
    doc = (REPO / "docs/runbooks/alerting.md").read_text(encoding="utf-8")
    section = doc.split(f"\n## {alert}\n", 1)[1].split("\n## ", 1)[0]
    event = LOG_ALERTS[alert][0].replace(RETRY, "_publish_retry_")
    places = _logged_fields(event)
    first = section.split("\n1. ", 1)[1].split("\n2. ", 1)[0]
    assert "names the turn" not in section
    # every field of the code, and no other: `request_id` and the like come from the request, not from the call
    named = set(re.findall(r"`([a-z]+(?:_[a-z]+)*)`", first.split("The line holds", 1)[1]))
    ids = {"request_id", "correlation_id", "turn_id"}
    assert named - ids == set.union(*places) - ids
    for name in ("correlation_id", "turn_id"):
        if any(name in fields for fields in places):
            assert f"`{name}`" in first
    if any("user_id" not in fields for fields in places):
        assert "no user" in first
        assert "(#from-a-line-to-a-person)" in section or "Nothing leads from it to a person" in first
    if "session_id" not in set.union(*places):
        assert "session of each line" not in section


def test_the_runbook_tells_how_to_get_from_a_line_to_a_person():
    doc = (REPO / "docs/runbooks/alerting.md").read_text(encoding="utf-8")
    text = doc.split("\n### From a line to a person\n", 1)[1].split("\n## ", 1)[0]
    assert '{service=~".+"} |= "<request id>"' in text and '{service=~".+"} |= "<correlation id>"' in text
    # the query on the audit trail names columns that exist
    (columns,) = re.findall(r"SELECT ([\w, ]+) FROM audit_events WHERE request_id = '<request id>' OR correlation_id = '<correlation id>'", text)
    schema = (REPO / "src/solace_security/audit_runtime.py").read_text(encoding="utf-8")
    inserted = schema.split("INSERT INTO audit_events (", 1)[1].split(")", 1)[0]
    for column in columns.split(", "):
        assert re.search(rf"\b{column}\b", inserted), column
    # the lines that carry the user of a turn
    code = _code()
    for event in ("chat_request_received", "websocket_connected", "safety_check_requested"):
        assert f"`{event}`" in text and f'"{event}"' in code, event


def test_the_runbook_says_what_an_outage_of_the_pipeline_loses():
    doc = (REPO / "docs/runbooks/alerting.md").read_text(encoding="utf-8")
    down = " ".join(doc.split("\n## LogPipelineDown\n", 1)[1].split("\n## ", 1)[0].split())
    # a full disk: Loki goes on to say yes to every line
    assert "Loki then refuses lines" not in doc and "holds them in memory only" in down
    # Loki is not the only place to look: what Alloy had in hand is lost when Alloy itself restarts
    assert "docker compose logs" in down


def _runbook(title):
    doc = (REPO / "docs/runbooks/alerting.md").read_text(encoding="utf-8")
    return doc.split(f"\n## {title}\n", 1)[1].split("\n## ", 1)[0]


def _rotation():
    """``(MB of one file, MB of all files)`` that Docker keeps of a shipped container in strict."""
    kept = set()
    for file, names in (("docker-compose.prod.yml", set(APP_SERVICES) | {"migrate"}), (FRAGMENT, {"alertmanager"})):
        services = load_compose_yaml((REPO / file).read_text(encoding="utf-8"))["services"]
        for name in names:
            options = services[name]["logging"]["options"]
            size = int(re.fullmatch(r"(\d+)m", options["max-size"]).group(1))
            kept.add((size, size * int(options["max-file"])))
    (one,) = kept
    return one


def test_the_runbook_says_that_a_running_container_loses_lines_too():
    """Docker rotates the files on while Loki or Alloy is down: nothing was removed or restarted, and lines are gone."""
    file_mb, all_mb = _rotation()
    limits = _runbook("Finding logs").split("Limits of the copy:", 1)[1].split("### ", 1)[0]
    assert "Lost are only" not in limits
    (rotated,) = (line for line in limits.splitlines() if "The lines that Docker rotates away" in line)
    assert "Loki or Alloy" in rotated and "still running" in rotated
    assert f"{file_mb} MB" in rotated and f"{all_mb} MB" in rotated and "no error" in rotated
    # the services that are not copied have no other place at all
    assert f"{all_mb} MB" in _runbook("Finding logs").split("```bash", 1)[0]


def test_the_runbook_never_takes_an_empty_answer_after_an_outage_as_proof():
    _, all_mb = _rotation()
    down = _runbook("LogPipelineDown")
    (step,) = (line for line in down.splitlines() if line.startswith("3. "))
    # no condition: a container that nobody touched can have lost its lines as well
    assert "**An empty answer is no proof**, " in step and "no proof** if" not in step
    assert "Always search the containers too" in step and "docker compose logs --since" in step
    # what cannot be searched any more goes to a person, for the whole outage
    gone = down.split("\n4. ", 1)[1].split("**Escalate**", 1)[0]
    assert f"{all_mb} MB" in gone and "replaced" in gone
    assert "clinical lead" in gone and "whole outage" in gone and "more than an hour" in gone
    # Docker writes to the disk that is full
    (disk,) = (line for line in down.splitlines() if line.startswith("2. "))
    assert "nothing is lost" not in disk and "Docker" in disk


def _alerted_events():
    """Every event name that a rule of the file matches, with the alternatives of a group written out."""
    events = set()
    for rule in _log_rules():
        (matcher,) = set(re.findall(r'\| json \| event=~?"([^"]+)"', rule["expr"]))   # one event, also in a rule of two parts
        names = _names(matcher)
        assert all(re.fullmatch(r"\w+", name) for name in names), matcher
        events |= set(names)
    return events


def test_the_search_after_an_outage_finds_the_event_of_every_log_alert():
    """A line that comes late fires no alert, so the search of the runbook is all that is left: it leaves out none."""
    (step,) = (line for line in _runbook("LogPipelineDown").splitlines() if line.startswith("3. "))
    (pattern,) = re.findall(r'\|~ "([^"]+)"', step)
    events = _alerted_events()
    assert {event for event in events if not re.search(pattern, event)} == set()
    # and no word that finds nothing: a renamed event would leave it behind
    assert {word for word in pattern.split("|") if not any(word in event for event in events)} == set()
    # the search in the containers takes the same words
    assert '| grep -E "<the same words>"' in step


def test_the_runbook_shows_a_part_of_the_pipeline_that_has_stopped():
    """`docker compose ps` leaves out a container that is not running, and says nothing about it."""
    (step,) = (line for line in _runbook("LogPipelineDown").splitlines() if line.startswith("1. "))
    assert "`docker compose ps -a alloy loki docker-socket-proxy`" in step


def test_the_list_of_the_oldest_lines_has_every_service_that_is_copied():
    """`docker compose config --services` leaves out a service with a profile."""
    assert "in $(docker compose config --services); do" in _runbook("LogPipelineDown")
    listed = {}
    for file in ("docker-compose.yml", "docker-compose.prod.yml", FRAGMENT):
        for name, service in load_compose_yaml((REPO / file).read_text(encoding="utf-8"))["services"].items():
            listed[name] = listed.get(name, True) and not (service or {}).get("profiles")
    assert {name for name in SHIPPED if not listed.get(name)} == set()


def test_prometheus_watches_the_log_pipeline():
    cfg = yaml.safe_load((REPO / "infrastructure/prometheus/prometheus.yml").read_text(encoding="utf-8"))
    targets = {j["job_name"]: [(t, s["labels"]["service"]) for s in j["static_configs"] for t in s["targets"]]
               for j in cfg["scrape_configs"] if j["job_name"] in ("loki", "alloy")}
    assert targets == {"loki": [("loki:3100", "loki")], "alloy": [("alloy:12345", "alloy")]}
    doc = yaml.safe_load((REPO / "infrastructure/prometheus/rules/solace.yml").read_text(encoding="utf-8"))
    (rule,) = (r for g in doc["groups"] for r in g["rules"] if r["alert"] == "LogPipelineDown")
    assert rule["labels"] == {"severity": "page", "path": "crisis"} and 'up{job=~"loki|alloy"} == 0' in rule["expr"]
    # up is 1 while Alloy cannot ask Docker, or Loki refuses its lines
    for metric in PIPELINE_METRICS:
        assert f"increase({metric}{{" in rule["expr"], metric


def test_the_runbook_tells_how_to_find_logs():
    doc = (REPO / "docs/runbooks/alerting.md").read_text(encoding="utf-8")
    text = " ".join(doc.split("\n## Finding logs\n", 1)[1].split("\n## ", 1)[0].split())
    assert "31 days" in text and "query_range" in text and '{service="safety-service"}' in text
    assert "docker compose logs" in text and "audit" in text


# --- real containers ------------------------------------------------------------------------------------------------

@pytest.mark.integration
@pytest.mark.realinfra
def test_loki_config_is_valid():
    out = subprocess.run(["docker", "run", "--rm", "-v", f"{LOKI_DIR}:/etc/loki:ro", LOKI_IMAGE,  # noqa: S603, S607
                          "-config.file=/etc/loki/loki-config.yml", "-verify-config"],
                         capture_output=True, text=True, timeout=180)
    assert out.returncode == 0, out.stdout + out.stderr


def _docker(*args, check=True):
    out = subprocess.run(["docker", *args], capture_output=True, text=True, timeout=120)  # noqa: S603, S607
    assert not check or out.returncode == 0, out.stderr[-1500:]
    return out.stdout


def _wait(what, probe, timeout=180):
    deadline = time.monotonic() + timeout
    while True:
        found = probe()
        if found:
            return found
        assert time.monotonic() < deadline, f"not within {timeout}s: {what}"
        time.sleep(3)


class Pipeline:
    """The log pipeline of the fragment in a project of its own, with stand-ins that print lines."""

    def __init__(self, project):
        self.project, self.name, self.emitters = project, project.name, []

    def get(self, service, url):
        out = self.project.exec(service, "wget", "-q", "-O", "-", url)
        return json.loads(out) if out.lstrip().startswith(("{", "[")) else None

    def lines(self, selector):
        """``[(labels, line)]`` of the last hour."""
        query = urllib.parse.urlencode({"query": selector, "limit": 1000, "since": "1h"})
        answer = self.get("loki", f"http://127.0.0.1:3100/loki/api/v1/query_range?{query}")
        return [(s["stream"], v[1]) for s in (answer or {}).get("data", {}).get("result", []) for v in s["values"]]

    def emit(self, service, script, *, project=None, detach=True):
        name = f"{self.name}-emit-{secrets.token_hex(3)}"
        self.emitters.append(name)
        _docker("run", *(["-d"] if detach else []), "--name", name, "--network", "none",
                "--label", f"com.docker.compose.project={project or self.name}",
                "--label", f"com.docker.compose.service={service}", "--entrypoint", "/bin/sh", EMITTER_IMAGE, "-c", script)
        return name

    def metrics(self, service, port):
        """What ``service`` exports, asked from the network of the logs, as Prometheus does."""
        return _docker("run", "--rm", "--network", f"{self.name}_logs", "--entrypoint", "curl", EMITTER_IMAGE,
                       "-fsS", "-m", "20", f"http://{service}:{port}/metrics")

    def wait_for_loki(self):
        _wait("loki ready", lambda: "ready" in self.project.exec("loki", "wget", "-q", "-O", "-", "http://127.0.0.1:3100/ready"))

    def close(self):
        if self.emitters:
            _docker("rm", "-f", "-v", *self.emitters, check=False)
        self.project.down()


def _say(*records):
    return "; ".join(f"printf '%s\\n' '{json.dumps(r)}'" for r in records)


@contextmanager
def _started(tmp, alloy_config=None):
    """The pipeline, ready. ``alloy_config``: a file that takes the place of the config of the fragment."""
    from deploy.env.registry import write_synthetic_env
    from tests.deploy.conftest import ComposeProject
    env_file, override = tmp / "compose.env", tmp / "override.yml"
    write_synthetic_env(env_file, profile="dev", environment="development")
    with env_file.open("a", encoding="utf-8") as handle:
        handle.write("ALERTMANAGER_EMAIL_TO='ops@example.test'\nALERTMANAGER_EMAIL_FROM='alerts@example.test'\n"
                     "ALERTMANAGER_SMTP_SMARTHOST='mailpit:1025'\nALERTMANAGER_SMTP_REQUIRE_TLS='false'\n")
    # safety-service, as a stand-in that writes its last line while it stops; what it depends on is the fragment's own
    stops_with = json.dumps(_fragment()["services"]["safety-service"]["depends_on"])
    override.write_text(f"""services:
  safety-service: !override
    image: {EMITTER_IMAGE}
    entrypoint: ["/bin/sh", "-c", 'trap "sleep 4; echo stop-marker-line; exit 0" TERM; while true; do sleep 1; done']
    network_mode: none
    stop_grace_period: 30s
    depends_on: {stops_with}
""" + (f"  alloy:\n    volumes: ['{alloy_config}:/etc/alloy/config.alloy:ro']\n" if alloy_config else ""), encoding="utf-8")
    name = f"solace-ws0414-{secrets.token_hex(4)}"
    project = ComposeProject(name, env_file, files=["docker-compose.yml", FRAGMENT, LOKI_E2E, str(override)])
    stack = Pipeline(project)
    try:
        project.up(["alloy", "alertmanager"], wait=False)
        stack.wait_for_loki()
        yield stack
    finally:
        stack.close()


@pytest.fixture(scope="module")
def pipeline(tmp_path_factory):
    with _started(tmp_path_factory.mktemp("logs")) as stack:
        yield stack


@pytest.mark.integration
@pytest.mark.realinfra
@pytest.mark.parametrize("service", ["loki", "alloy"])
def test_both_run_confined(pipeline, service):
    status = pipeline.project.call(service, "cat", "/proc/1/status")
    assert "CapEff:\t0000000000000000" in status and "NoNewPrivs:\t1" in status and "Uid:\t0\t" not in status
    assert "Read-only file system" in pipeline.project.exec(service, "touch", "/etc/probe")


@pytest.mark.integration
@pytest.mark.realinfra
def test_nobody_on_the_monitoring_network_reaches_the_logs(pipeline):
    """Caddy and jaeger are there. Loki has no login: whoever reaches it reads every line and can stop it."""
    def answers(network, url):
        return _docker("run", "--rm", "--network", f"{pipeline.name}_{network}", "--entrypoint", "/bin/sh", EMITTER_IMAGE,
                       "-c", f"curl -s -m 5 -o /dev/null {url} && echo yes || echo no").strip()

    assert answers("monitoring", "http://alertmanager:9093/-/ready") == "yes"   # so the network works
    assert [answers("monitoring", url) for url in ("http://loki:3100/ready", "http://alloy:12345/-/ready")] == ["no", "no"]
    assert answers("logs", "http://loki:3100/ready") == "yes"
    # and the e2e fragment still gives the test process its port
    port = pipeline.project._check("port", pipeline.project._call(["port", "loki", "3100"])).stdout.strip()
    assert port.startswith("127.0.0.1:")
    with urllib.request.urlopen(f"http://{port}/ready", timeout=10) as answer:  # noqa: S310
        assert answer.status == 200


@pytest.mark.integration
@pytest.mark.realinfra
def test_lines_are_shipped_with_two_labels_for_the_allowed_services_only(pipeline):
    mark = f"ship-{secrets.token_hex(6)}"
    # it ends, as migrate does: its lines must arrive. (One that ends within about 10 s of its start is not read.)
    pipeline.emit("migrate", f"echo {mark}-exited; sleep 20")
    running = pipeline.emit("user-service", f"echo {mark}-first; sleep 600")
    pipeline.emit("postgres", f"echo {mark}-database; sleep 600")
    pipeline.emit("therapy-service", f"echo {mark}-foreign; sleep 600", project=f"{pipeline.name}-other")
    found = _wait("both lines", lambda: (got := pipeline.lines(f'{{service=~".+"}} |= "{mark}"')) and len(got) >= 2 and got)
    time.sleep(15)   # time enough for a line that must not be there
    found = pipeline.lines(f'{{service=~".+"}} |= "{mark}"')
    assert sorted(line for _, line in found) == [f"{mark}-exited", f"{mark}-first"], found   # each once
    for labels, _ in found:
        assert set(labels) - {"detected_level"} == {"service", "container"}, labels
    assert {labels["service"] for labels, _ in found} == {"migrate", "user-service"}
    assert {labels["container"] for labels, line in found if line.endswith("first")} == {running}


@pytest.mark.integration
@pytest.mark.realinfra
def test_lines_keep_coming_after_a_restart_and_survive_the_removal_of_the_container(pipeline):
    mark = f"restart-{secrets.token_hex(6)}"
    name = pipeline.emit("memory-service", f"echo {mark}-$(date +%s%N); sleep 600")

    def count():
        return len({line for _, line in pipeline.lines(f'{{service="memory-service"}} |= "{mark}"')})

    _wait("the first line", lambda: count() == 1)
    _docker("restart", "-t", "1", name)   # as autoheal does: the same container
    _wait("the line after the restart", lambda: count() == 2)
    _docker("rm", "-f", "-v", name)
    pipeline.emitters.remove(name)
    assert count() == 2


@pytest.mark.integration
@pytest.mark.realinfra
def test_the_metrics_of_the_pipeline_alert_exist(pipeline):
    """A renamed metric would silence LogPipelineDown for ever."""
    exported = {service: pipeline.metrics(service, port) for service, port in (("loki", 3100), ("alloy", 12345))}
    assert [m for m, service in PIPELINE_METRICS.items() if f"# TYPE {m} counter" not in exported[service]] == []


@pytest.mark.integration
@pytest.mark.realinfra
def test_every_log_alert_reaches_alertmanager_without_a_field_of_the_line(pipeline):
    ids = {"user_id": "00000000-0000-4000-8000-00000000c0de", "session_id": "synthetic-session", "level": "critical"}
    records = [{"event": event, **ids} for matcher, _ in LOG_ALERTS.values() for event in _names(matcher)]
    records += [{"event": "consent_claim_unavailable", **ids, "n": n} for n in range(6)]
    records += [{"event": "erasure_repeat_failed", **ids, "n": n} for n in range(3)]
    pipeline.emit("safety-service", _say(*records) + "; sleep 600")
    # five in ten minutes are passing faults (WS-13.F9): neither part of the alert may speak of them
    pipeline.emit("personality-service", _say(*({"event": "consent_claim_unavailable", **ids, "n": n} for n in range(5)),
                                               *({"event": "erasure_repeat_failed", **ids, "n": n} for n in range(2))) + "; sleep 600")
    # an event name anywhere but in the event field pages nobody
    pipeline.emit("analytics-service", _say({"event": "request_completed", "request_id": "safety_crisis_record_lost"}) + "; sleep 600")

    def alerts():
        answer = pipeline.get("alertmanager", "http://127.0.0.1:9093/api/v2/alerts") or []
        names = {(a["labels"]["alertname"], a["labels"].get("failing")) for a in answer}
        return answer if names >= {(n, f) for n in LOG_ALERTS for f in (None, "now")} else None

    _wait("every log alert in Alertmanager", alerts, timeout=240)
    _wait("the five lines", lambda: len(pipeline.lines('{service="personality-service"} |= "consent_claim_unavailable"')) == 5)
    time.sleep(65)   # two more looks of the ruler (evaluation_interval 30s)
    found = alerts()
    assert found
    for alert in found:
        assert alert["labels"].get("service") == "safety-service", alert["labels"]
        assert set(alert["labels"]) <= {"alertname", "service", "severity", "path", "failing"}, alert["labels"]
        assert ids["user_id"] not in json.dumps(alert)
    # both parts are in one group: one mail, not two
    groups = pipeline.get("alertmanager", "http://127.0.0.1:9093/api/v2/alerts/groups")
    (consent,) = (g for g in groups if g["labels"]["alertname"] == "ConsentClaimUnavailable")
    assert consent["labels"]["service"] == "safety-service" and len(consent["alerts"]) == 2


@pytest.mark.integration
@pytest.mark.realinfra
def test_a_line_written_while_the_stack_stops_is_shipped(pipeline):
    pipeline.project.up(["safety-service"], wait=False)
    time.sleep(20)   # alloy has found it and reads it
    pipeline.project._check("stop", pipeline.project._call(["stop"], timeout=200))
    pipeline.project._check("start loki", pipeline.project._call(["start", "loki"], timeout=200))
    pipeline.wait_for_loki()
    assert _wait("the line of the stop", lambda: pipeline.lines('{service="safety-service"} |= "stop-marker-line"'))


@pytest.mark.integration
@pytest.mark.realinfra
def test_no_line_is_lost_while_loki_is_down_for_longer_than_a_limit_of_retries(tmp_path):
    """The shipped config, with a shorter pause between the tries: ten of them, the default limit, are over in 15 s."""
    config = tmp_path / "config.alloy"
    quick, changed = re.subn(r'(max_backoff_period\s*=\s*)"30s"', r'\1"1s"', ALLOY_CONFIG.read_text(encoding="utf-8"))
    assert changed == 1
    config.write_text(quick, encoding="utf-8")
    config.chmod(0o644)
    mark = f"outage-{secrets.token_hex(6)}"
    with _started(tmp_path, alloy_config=config) as stack:
        stack.emit("therapy-service", f"i=0; while [ $i -lt 90 ]; do echo {mark}-$i-; i=$((i+1)); sleep 1; done; sleep 600")
        _wait("the first line", lambda: stack.lines(f'{{service="therapy-service"}} |= "{mark}"'))
        stack.project.stop("loki")
        time.sleep(60)
        # what LogPipelineDown sees meanwhile
        assert re.search(r"^loki_write_batch_retries_total\{[^}]*\} [1-9]", stack.metrics("alloy", 12345), re.M)
        stack.project._check("start loki", stack.project._call(["start", "loki"], timeout=200))
        stack.wait_for_loki()
        wanted = {f"{mark}-{i}-" for i in range(90)}

        def missing():
            return wanted - {line for _, line in stack.lines(f'{{service="therapy-service"}} |= "{mark}"')}

        _wait("every line of the outage", lambda: not missing(), timeout=120)
        assert not re.search(r"^loki_write_dropped_entries_total\{[^}]*\} [1-9]", stack.metrics("alloy", 12345), re.M)


@pytest.mark.integration
@pytest.mark.realinfra
def test_the_command_of_the_runbook_shows_whose_lines_docker_has_rotated_away(tmp_path):
    """One service that wrote more than Docker keeps, and one that did not, neither restarted or replaced; one that was
    stopped, and one whose container is gone: each has a row."""
    (command,) = re.findall(r"^\s*(for s in .*; done)$", _runbook("LogPipelineDown"), re.M)
    noisy = "sleep 5; i=0; while [ $$i -lt 6000 ]; do echo $$i-synthetic-line-to-fill-the-files; i=$$((i+1)); done"
    file = tmp_path / "compose.yml"
    file.write_text(json.dumps({"services": {name: {
        "image": EMITTER_IMAGE, "network_mode": "none", "stop_grace_period": "0s",
        "entrypoint": ["/bin/sh", "-c", f"echo first-synthetic; {script}; sleep 600"],
        "logging": {"driver": "json-file", "options": {"max-size": "100k", "max-file": "3"}},
    } for name, script in (("noisy", noisy), ("quiet", "true"), ("stopped", "true"), ("removed", "true"))}}), encoding="utf-8")
    env = {**os.environ, "COMPOSE_FILE": str(file), "COMPOSE_PROJECT_NAME": f"solace-ws0414-{secrets.token_hex(4)}"}

    def run(*args):
        return subprocess.run(args, env=env, capture_output=True, text=True, timeout=180, check=True).stdout  # noqa: S603

    def after_its_start(name, first):
        """Seconds between the start of the container and the first line that Docker still has."""
        started = run("docker", "inspect", "-f", "{{.State.StartedAt}}", run("docker", "compose", "ps", "-a", "-q", name).strip())
        return (datetime.fromisoformat(first) - datetime.fromisoformat(started[:19])).total_seconds()

    try:
        run("docker", "compose", "up", "-d")
        _wait("the last line", lambda: "5999-" in run("docker", "compose", "logs", "--no-log-prefix", "noisy"), timeout=60)
        run("docker", "compose", "stop", "stopped")
        run("docker", "compose", "rm", "--stop", "--force", "removed")
        out = run("bash", "-c", command)
        first = dict(line.split(" ", 1) for line in out.splitlines())
        assert set(first) == {"noisy", "quiet", "stopped", "removed"} and "synthetic" not in out   # the times only, nothing of a line
        assert first["removed"] == "" and "No time" in _runbook("LogPipelineDown")
        assert after_its_start("stopped", first["stopped"]) < 4, out
        assert after_its_start("quiet", first["quiet"]) < 4 <= after_its_start("noisy", first["noisy"]), out
    finally:
        run("docker", "compose", "down")
