"""MVP-039 (WS-05.17, WS-05.18): the W4 suite accepts a drill and an alert that passed, and names the hop of each that did
not. No Docker. The account and token cases are in test_mvp_039_w4_accounts_suite.py."""
from __future__ import annotations

import json
import re
from types import SimpleNamespace

import pytest
import yaml

from solace_testing import e2e
from solace_testing.e2e_manifest import HopFailure
from tests.e2e import test_mvp_119_autoheal_restart as autoheal
from tests.e2e import test_w1_crisis_faults as faults
from tests.e2e import test_w4_enterprise as suite

GOOD = {"checks": {"checksum_users": True, "audit_chain": True}, "failed_step": None, "rpo_seconds": 150, "rto_seconds": 90,
        "backup_target": "local", "target_note": "local, D-25"}


@pytest.fixture
def judge(monkeypatch, tmp_path):
    """``judge(report, code)`` runs the suite on a drill with that result; returns the arguments and the order of the calls."""
    def _judge(changed=None, code=0, fragment=True, caddy=True):
        if not fragment:
            monkeypatch.setattr(e2e, "BACKUP_FILE", tmp_path / "docker-compose.backup.yml")
        config, calls = e2e.StackConfig("strict", "production", lane="zzut", run_dir=tmp_path), []

        def main(argv):
            calls.append(argv)
            if code != 2:
                (tmp_path / "restore-drill.json").write_text(json.dumps({**GOOD, **(changed or {})}), encoding="utf-8")
            return code

        def reattach():
            calls.append("reattach")
            if not caddy:
                raise e2e.ComposeError('docker compose port caddy 8080 exited 1:\nservice "caddy" is not running')

        monkeypatch.setattr(suite.restore_drill, "main", main)
        stack = SimpleNamespace(config=config, project=config.project, reattach=reattach)
        try:
            suite.test_restore_drill_meets_rpo_and_rto(stack)
        except HopFailure as failure:
            _judge.said = str(failure)
            return failure.hop, calls
        return None, calls

    return _judge


def test_a_drill_that_passed_is_accepted_and_the_stack_gets_its_new_ports(judge, monkeypatch, tmp_path):
    drive = suite.restore_drill.main
    hop, (argv, *rest) = judge()
    assert hop is None and rest == ["reattach"]
    # and the real driver takes what the suite gives it, for the very stack of the session
    (tmp_path / e2e.RUN_MARKER).write_text("", encoding="utf-8")
    (tmp_path / "e2e.env").write_text('ENVIRONMENT="production"\n', encoding="utf-8")
    configs = []
    monkeypatch.setattr(suite.restore_drill.Drill, "run", lambda drill: configs.append(drill.config))
    drive(argv)
    assert configs == [e2e.StackConfig("strict", "production", project="solace-e2e-zzut", run_dir=tmp_path)]


def test_without_the_backup_file_the_suite_says_that_nothing_is_backed_up(judge):
    assert judge(fragment=False) == ("backup_fragment", [])


@pytest.mark.parametrize(("changed", "code"), [
    ({"checks": {"checksum_users": False}}, 1), ({"checks": {"checksum_users": False}}, 0), ({}, 1), ({"failed_step": "start"}, 0),
    ({"rpo_seconds": 901}, 0), ({"rto_seconds": 14401}, 0), ({"backup_target": ""}, 0), ({"target_note": "the local one"}, 0),
], ids=["failed", "a check", "exit code", "a step", "rpo", "rto", "no target", "no note"])
def test_a_drill_that_failed_is_not_accepted(judge, changed, code):
    hop, calls = judge(changed, code)
    assert hop == "restore_drill" and calls[-1] == "reattach"


@pytest.mark.parametrize(("step", "caddy"), [("restore", False), ("destroy", False), ("compare", True)])
def test_the_failure_names_the_step_and_the_checks_also_when_the_edge_is_down(judge, step, caddy):
    """After the step ``destroy`` nothing publishes a port, so the new ports cannot be read."""
    checks = dict.fromkeys(suite.restore_drill.CHECKS, False)
    hop, calls = judge({"checks": checks, "failed_step": step}, 1, caddy=caddy)
    assert hop == "restore_drill" and calls[-1] == "reattach"
    assert f"failed step: {step}, failed checks: {list(checks)}" in judge.said and "caddy" not in judge.said


def test_a_drill_that_refused_wrote_no_report_and_the_failure_says_so(judge):
    hop, _ = judge(code=2)
    assert hop == "restore_drill" and "exit code 2" in judge.said


def test_a_drill_that_passed_with_an_edge_that_is_down_is_not_accepted(judge):
    hop, _ = judge(caddy=False)
    assert hop == "restore_drill" and "caddy" in judge.said


# ---------------------------------------------------------------------------------------------------- alerts (WS-05.18)


class _Alerts:
    """A stack whose containers are only a log: ``log`` holds every fault, wait and mail in their order."""

    config = SimpleNamespace(profile="strict")

    def __init__(self, *, mail=True, quiet=True, restarts=True, healthy=True, scraped=True, stale_statuses=2):
        self.scraped = scraped
        self.mail, self.quiet, self.restarts, self.healthy, self.stale_statuses = mail, quiet, restarts, healthy, stale_statuses
        self.log, self.now, self.started, self.hung = [], 0.0, "t0", False
        self.fault = SimpleNamespace(stop=lambda *s: self.log.append(("stop", *s)), start=lambda *s: self.log.append(("start", *s)),
                                     unpause=None)
        self.not_live = frozenset()

    def sleep(self, seconds):
        self.now += seconds
        if self.hung and self.restarts and self.now >= 100:
            self.started, self.hung = "t1", False

    def compose(self, *args, check=True, timeout=0.0):
        if args == ("ps", "-q", suite.HUNG_SERVICE):
            return SimpleNamespace(stdout="c1\n")
        self.log.append(args)
        if args[:2] == ("kill", "-s"):
            self.hung = args[2] == "SIGSTOP"
        if args[-1] == "status":
            assert check is False
            self.stale_statuses -= 1
            return SimpleNamespace(returncode=1 if self.stale_statuses >= 0 else 0)
        return SimpleNamespace(returncode=0, stdout="")

    def state(self, container):
        assert container == "c1"
        if self.hung:       # Docker calls it healthy until its health check has failed often enough
            health = "healthy" if self.now < 30 else "unhealthy"
        else:
            health = "healthy" if self.started == "t0" or self.now >= 120 else "starting"
        return self.started, health if self.healthy else "unhealthy"

    def wait_alert_quiet(self, _stack, alertname, timeout, *, service=None):
        self.log.append(("quiet", alertname, service))
        if not self.quiet:
            raise TimeoutError("still firing")
        return frozenset({"old"})

    def wait_scraped(self, _stack, service, timeout):
        self.log.append(("scraped", service))
        if not self.scraped:
            raise TimeoutError("not scraped")

    def logs(self, service):
        assert service == "autoheal"
        return "Container /x (c1) found to be unhealthy"

    def wait_for_alert(self, _stack, alertname, timeout, *, seen=frozenset(), service=None):
        assert seen == {"old"}
        self.log.append(("mail", alertname, service, timeout))
        if service == suite.HUNG_SERVICE:       # the window counts from here, and nothing is scraped before
            assert self.state("c1") == ("t1", "healthy")
        if not self.mail:
            raise TimeoutError("no mail")


@pytest.fixture
def alerts(monkeypatch):
    def _alerts(**world):
        it = _Alerts(**world)
        for module in (suite, autoheal):
            monkeypatch.setattr(module, "wait_alert_quiet", it.wait_alert_quiet)
            monkeypatch.setattr(module, "wait_scraped", it.wait_scraped)
            monkeypatch.setattr(module, "wait_for_alert", it.wait_for_alert)
            monkeypatch.setattr(module, "wait_ready", lambda _stack, service, _timeout: it.log.append(("ready", service)))
            monkeypatch.setattr(module, "_state", it.state)
            monkeypatch.setattr(module, "time", SimpleNamespace(monotonic=lambda: it.now, sleep=it.sleep))
        monkeypatch.setattr(autoheal, "SERVICE", suite.HUNG_SERVICE)
        monkeypatch.setattr(faults, "wait_ready", lambda _stack, service, _timeout: it.log.append(("ready", service)))
        return it
    return _alerts


NOTIFICATION, BACKUP = "notification-service", ("run", "--rm", "-T", "backup")


@pytest.mark.parametrize("mail", [True, False])
def test_notification_starts_again_whether_the_mail_came_or_not(alerts, mail):
    stack = alerts(mail=mail)
    if mail:
        suite.test_stopping_notification_fires_the_crisis_path_alert_within_5_minutes(stack)
    else:
        with pytest.raises(HopFailure) as failed:
            suite.test_stopping_notification_fires_the_crisis_path_alert_within_5_minutes(stack)
        assert failed.value.hop == "crisis_path_alert"
    assert stack.log[:4] == [("quiet", "ServiceNotReady", NOTIFICATION), ("stop", NOTIFICATION),
                             ("mail", "ServiceNotReady", NOTIFICATION, 300), ("start", NOTIFICATION)]
    assert ("ready", NOTIFICATION) in stack.log[4:]


@pytest.mark.parametrize("mail", [True, False])
def test_the_agent_is_stopped_before_its_stamps_are_aged_and_backs_up_again(alerts, mail):
    stack = alerts(mail=mail)
    if mail:
        suite.test_w4_fault_alerts_fire(stack, "BackupStale")
    else:
        with pytest.raises(HopFailure) as failed:
            suite.test_w4_fault_alerts_fire(stack, "BackupStale")
        assert failed.value.hop == "w4_alert"
    assert stack.log == [("quiet", "BackupStale", None), ("stop", "pg-backup"), (*BACKUP, "age-metric", "100000"),
                         ("mail", "BackupStale", None, 420), ("start", "pg-backup"), *[(*BACKUP, "status")] * 3]


def test_an_agent_that_does_not_back_up_again_is_named(alerts):
    with pytest.raises(HopFailure) as failed:
        suite.test_w4_fault_alerts_fire(alerts(stale_statuses=10_000), "BackupStale")
    assert failed.value.hop == "stack_restored"


@pytest.mark.parametrize(("world", "named"), [({}, None), ({"mail": False}, "w4_alert"), ({"restarts": False}, "w4_fault"),
                                              ({"healthy": False}, "w4_fault")])
def test_a_service_that_hangs_is_never_left_hanging(alerts, world, named):
    stack = alerts(**world)
    if named is None:
        suite.test_w4_fault_alerts_fire(stack, "ContainerUnhealthy")
    else:
        with pytest.raises(HopFailure) as failed:
            suite.test_w4_fault_alerts_fire(stack, "ContainerUnhealthy")
        assert failed.value.hop == named
    hung = suite.HUNG_SERVICE
    assert stack.log[0] == ("quiet", "ContainerUnhealthy", hung) and stack.log[-1] == ("ready", hung) and not stack.hung
    signals = [args[2] for args in stack.log if args[:2] == ("kill", "-s")]
    # one that autoheal restarted runs already, and a signal to it would prove nothing
    assert signals == {"restarts": ["SIGSTOP", "SIGCONT"], "healthy": ["SIGCONT"]}.get(next(iter(world), ""), ["SIGSTOP"])
    if named in (None, "w4_alert"):
        assert ("mail", "ContainerUnhealthy", hung, 180) in stack.log


HANGS = {"enterprise": lambda stack: suite.test_w4_fault_alerts_fire(stack, "ContainerUnhealthy"),
         "autoheal": lambda stack: autoheal.test_hung_service_is_restarted(stack)}


@pytest.mark.parametrize("run", HANGS)
@pytest.mark.parametrize("scraped", [True, False])
def test_a_service_hangs_only_after_prometheus_has_seen_it(alerts, run, scraped):
    """The rule compares two start times. Of a service that hangs before the first scrape there is only the later one."""
    stack = alerts(scraped=scraped, mail=False)
    with pytest.raises(HopFailure):
        HANGS[run](stack)
    order = [entry[:3] for entry in stack.log if entry[0] == "scraped" or entry[:3] == ("kill", "-s", "SIGSTOP")]
    assert order == [("scraped", suite.HUNG_SERVICE)] + ([("kill", "-s", "SIGSTOP")] if scraped else [])


def test_an_alert_of_before_stops_the_case_before_any_fault(alerts):
    for run in (lambda stack: suite.test_w4_fault_alerts_fire(stack, "BackupStale"),
                suite.test_stopping_notification_fires_the_crisis_path_alert_within_5_minutes):
        stack = alerts(quiet=False)
        with pytest.raises(HopFailure) as failed:
            run(stack)
        assert failed.value.hop == "alert_quiet" and [entry[0] for entry in stack.log] == ["quiet"]


def test_the_windows_are_those_of_the_rules():
    rules = yaml.safe_load((e2e.ROOT / "infrastructure" / "prometheus" / "rules" / "solace.yml").read_text(encoding="utf-8"))
    windows = {rule["alert"]: rule["for"] for group in rules["groups"] for rule in group["rules"]
               if rule.get("alert") in suite.RULE_WINDOW_S}
    seconds = {name: int(window[:-1]) * {"s": 1, "m": 60}[window[-1]] for name, window in windows.items()}
    assert seconds == suite.RULE_WINDOW_S
    text = (e2e.ROOT / "infrastructure" / "prometheus" / "rules" / "solace.yml").read_text(encoding="utf-8")
    limit = re.search(r'store="postgres_base"\}\[30m\]\)\) > (\d+)', text)
    assert suite.STALE_S > int(limit[1])


def test_the_hung_service_is_one_that_autoheal_restarts():
    compose = e2e.load_compose_yaml((e2e.ROOT / "docker-compose.yml").read_text(encoding="utf-8"))
    assert str(compose["services"][suite.HUNG_SERVICE]["labels"]["solace.autoheal"]) == "true"
