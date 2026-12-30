"""``python -m deploy.aws preflight | status | session`` and what it says about missing programs (WS-03.F9).

The stubs and the synthetic settings are those of test_aws_setup.py. ``preflight`` only reads: it ticks no box, and a point
that it cannot see is "not checked" with the reason, never "ready".
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

_spec = importlib.util.spec_from_file_location("aws_setup_world", Path(__file__).with_name("test_aws_setup.py"))
setup = importlib.util.module_from_spec(_spec)
sys.modules["aws_setup_world"] = setup
_spec.loader.exec_module(setup)

REPO, INSTANCE, TOPIC, WHEN = setup.REPO, setup.INSTANCE, setup.TOPIC, setup.WHEN
done, expect_host, expect_no_stack = setup.done, setup.expect_host, setup.expect_no_stack
PRR = REPO / "docs/release/PRR.md"
AGE = ["age1" + "q" * 58, "age1" + "p" * 58]       # the shape of a public key; synthetic


@pytest.fixture
def world(tmp_path):
    made = setup.World(tmp_path)
    made.settings()
    made.answers.append((lambda argv: argv[1:] == ["--version"], done(out=b"aws-cli/2.31.0 Python/3.13 Windows/11")))
    return made


def points(world) -> dict[str, list[str]]:
    found: dict[str, list[str]] = {"ready": [], "missing": [], "not checked": []}
    for line in world.text.splitlines():
        if match := re.match(r"(ready|missing|not checked): (.*)", line):
            found[match[1]].append(match[2])
    return found


def one(world, state: str, text: str) -> str:
    (line,) = [line for line in points(world)[state] if text in line]
    return line


# --------------------------------------------------------------------------- programs and packages


@pytest.mark.parametrize(("package", "what_for"), [("boto3", "AWS"), ("yaml", "settings")])
def test_a_missing_package_is_named_with_what_it_is_for(world, monkeypatch, package, what_for):
    from deploy.aws import __main__ as tool

    real = importlib.util.find_spec
    monkeypatch.setattr(tool, "find_spec", lambda name: None if name == package else real(name))
    assert world.tool("preflight") == 3
    assert package in world.text and what_for in world.text and "infrastructure/aws-staging/DEPLOY.md" in world.text


def test_the_tool_starts_without_the_packages_of_the_lock():
    """A fresh interpreter without site-packages: one plain message, no traceback."""
    env = {"PYTHONPATH": f"{REPO}{os.pathsep}{REPO / 'src'}", "PATH": os.environ["PATH"]}
    run = subprocess.run([sys._base_executable, "-S", "-m", "deploy.aws", "preflight"], cwd=REPO, env=env, capture_output=True, text=True)
    assert run.returncode == 3 and "boto3" in run.stdout and "Traceback" not in run.stderr + run.stdout


@pytest.mark.parametrize(("command", "program", "said"), [
    (("session",), "aws", "AWS CLI"), (("session",), "session-manager-plugin", "Session Manager plugin"),
    (("secrets-shell",), "docker", "Docker"), (("smtp-credentials", "--apply"), "docker", "Docker"),
    (("ship", "--rev", setup.REV), "git", "Git"),
])
def test_a_missing_program_is_named_with_what_it_is_for(world, command, program, said):
    world.programs.discard(program)
    assert world.tool(*command) == 3
    assert said in world.text and "needed to" in world.text and "https://" in world.text
    assert world.ran == [] and world.cloud.profiles == []


# --------------------------------------------------------------------------- preflight


def test_preflight_names_what_is_missing_on_this_machine_and_calls_aws_for_nothing_else(world):
    world.settings_file.unlink()
    world.programs -= {"docker", "session-manager-plugin"}
    assert world.tool("preflight") == 1
    assert "AWS CLI" in one(world, "ready", "AWS CLI") and one(world, "missing", "Docker") and one(world, "missing", "Session Manager plugin")
    assert "init" in one(world, "missing", "settings file")
    assert "not checked" in world.text and world.cloud.profiles == []


def test_an_old_aws_cli_and_a_docker_that_does_not_run_are_missing(world):
    world.settings_file.unlink()
    world.answers.insert(0, (lambda argv: argv[1:] == ["--version"], done(out=b"aws-cli/1.32.0 Python/3.11")))
    world.answers.insert(0, (lambda argv: "info" in argv, done(1)))
    world.tool("preflight")
    assert "version 2" in one(world, "missing", "AWS CLI") and "start" in one(world, "missing", "Docker").lower()


def test_every_point_names_the_box_that_it_helps_to_prove_and_ticks_none(world):
    before = hashlib.sha256(PRR.read_bytes()).hexdigest()
    sections = re.findall(r"^## (.+)$", PRR.read_text(encoding="utf-8"), re.M)
    world.tool("preflight")              # no profile was announced: what needs AWS is "not checked"
    named = set(re.findall(r'PRR\.md "([^"]+)"', world.text))
    assert named and named <= set(sections)
    assert "ticks no box" in world.text and hashlib.sha256(PRR.read_bytes()).hexdigest() == before


@pytest.mark.parametrize("stage", ["grant", "mail", "host", "gate", "ship", "start", "pilot"])
def test_a_stage_without_aws_is_never_ready(world, stage):
    """Every call is refused: what depends on AWS says so, and the command does not end well."""
    def refused(who, profile):
        from deploy.aws import calls

        raise calls.Stop("no connection to AWS")

    world.cloud.connect = refused
    assert world.tool("preflight", "--for", stage) == 1
    unknown = points(world)["not checked"]
    assert unknown and all(re.search(r"\((X-\d\d|PRR)|because|: ", line) for line in unknown)
    assert [line for line in unknown if "no connection to AWS" in line]
    assert "Traceback" not in world.text


def test_an_empty_setting_is_one_short_point(world):
    world.settings(domain="", subnet_id="", crisis_mail_from="")
    world.cloud.connect = lambda who, profile: (_ for _ in ()).throw(OSError("off"))
    world.tool("preflight", "--for", "host")
    line = one(world, "missing", "settings")
    assert re.search(r"line \d+ domain, line \d+ subnet_id", line) and len(line) < 200
    assert str(world.home) not in world.text


def _escrow(world, keys):
    folder = world.root / "deploy/secrets"
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "escrow-recipients.txt").write_text("# comment\n" + "\n".join(keys) + "\n", encoding="utf-8")


@pytest.mark.parametrize(("keys", "state"), [([], "missing"), (AGE[:1], "missing"), (AGE, "ready")])
def test_ship_needs_two_custodians(world, keys, state):
    _escrow(world, keys)
    world.cloud.connect = lambda who, profile: (_ for _ in ()).throw(OSError("off"))
    world.tool("preflight", "--for", "ship")
    line = one(world, state, "escrow-recipients.txt")
    assert "X-07" in line and "Secrets rotation" in line


def test_ship_looks_at_the_encrypted_file_without_a_key(world):
    _escrow(world, AGE)
    world.cloud.connect = lambda who, profile: (_ for _ in ()).throw(OSError("off"))
    world.tool("preflight", "--for", "ship")
    assert "secrets-shell" in one(world, "missing", "staging.sops.yaml")
    (world.root / "deploy/secrets/staging.sops.yaml").write_text("DOMAIN: plain\n", encoding="utf-8")
    world.tool("preflight", "--for", "ship")
    assert re.search(r"\d+ problem", one(world, "missing", "staging.sops.yaml")) and "plain" not in world.text


def _alarms(world, *states):
    world.cloud.on("deployer", "cloudwatch").add_response("describe_alarms", {"MetricAlarms": [
        {"AlarmName": name, "StateValue": state, "ActionsEnabled": all(enabled)} for name, state, *enabled in states]},
        {"AlarmNamePrefix": "solace-staging-"})


def _subscriptions(world, *arns, topic=TOPIC):
    world.cloud.on("deployer", "sns").add_response("list_subscriptions_by_topic", {"Subscriptions": [
        {"SubscriptionArn": a, "Protocol": "email", "Endpoint": "host.alarms@example.com", "TopicArn": topic} for a in arns]},
        {"TopicArn": topic})


WATCH_TOPIC = TOPIC.replace("solace-staging-AlarmTopic", "solace-staging-watch-WatchTopic")


def _watch(world, *arns):
    """The stack of the watcher, whose topic is its own."""
    if not arns:
        return expect_no_stack(world, "deployer", "solace-staging-watch")
    world.cloud.on("deployer", "cfn").add_response("describe_stacks", {"Stacks": [{
        "StackName": "solace-staging-watch", "CreationTime": WHEN, "StackStatus": "CREATE_COMPLETE",
        "Outputs": [{"OutputKey": "WatchTopicArn", "OutputValue": WATCH_TOPIC}]}]}, {"StackName": "solace-staging-watch"})
    _subscriptions(world, *arns, topic=WATCH_TOPIC)


def _online(world, ping="Online"):
    world.cloud.on("deployer", "ssm").add_response("describe_instance_information", {"InstanceInformationList": [
        {"InstanceId": INSTANCE, "PingStatus": ping}]})


CONFIRMED = f"{TOPIC}:11111111-2222-3333-4444-555555555555"
WATCH_CONFIRMED = CONFIRMED.replace(TOPIC, WATCH_TOPIC)
HOST_OK = [("solace-staging-CpuAlarm-A", "OK"), ("solace-staging-MemoryAlarm-B", "OK")]
WATCHERS = [f"solace-staging-watch-{name}" for name in ("alert-path", "mail-relay", "edge")]


def _watchers(state, enabled=True):
    return [(name, state, enabled) for name in WATCHERS]


def test_status_says_what_is_not_well(world):
    world.cloud.signed_in("deployer")
    expect_host(world)
    _online(world, "ConnectionLost")
    _subscriptions(world, "PendingConfirmation")
    _watch(world, "PendingConfirmation")
    _alarms(world, HOST_OK[0], ("solace-staging-DataDiskAlarm-B", "INSUFFICIENT_DATA"), ("solace-staging-watch-edge", "ALARM"))
    assert world.tool("status") == 1
    world.cloud.all_used()
    assert "ConnectionLost" in one(world, "missing", INSTANCE)
    assert "Confirm subscription" in one(world, "missing", "mail of the host alarms")
    assert "Confirm subscription" in one(world, "missing", "mail of the watcher")
    host = one(world, "missing", "the alarms of the host:")
    assert "DataDiskAlarm" in host and "-edge" not in host and "CpuAlarm" not in host
    assert "solace-staging-watch-edge" in one(world, "missing", "the alarms of the stack watch")
    assert "host.alarms@example.com" not in world.text


def test_status_is_well_when_everything_answers(world):
    world.cloud.signed_in("deployer")
    expect_host(world)
    _online(world)
    _subscriptions(world, CONFIRMED)
    _watch(world, WATCH_CONFIRMED)
    _alarms(world, *HOST_OK, *_watchers("OK"))
    assert world.tool("status") == 0
    assert points(world)["missing"] == points(world)["not checked"] == [] and INSTANCE in world.text


@pytest.mark.parametrize("made", [False, True])
def test_before_the_first_start_the_host_is_well_and_the_watcher_waits(world, made):
    """Nobody can bring these alarms to OK before the product runs, so the owner must not wait for them (DEPLOY.md, step 6)."""
    world.cloud.signed_in("deployer")
    expect_host(world)
    _online(world)
    _subscriptions(world, CONFIRMED)
    _watch(world, *([WATCH_CONFIRMED] if made else []))
    _alarms(world, *HOST_OK, *(_watchers("ALARM") if made else []))
    assert world.tool("status") == 1
    line = one(world, "missing", "the alarms of the stack watch")
    assert ("Before the first start" in line) == made and ("stack watch --plan" in world.text) != made
    assert "The host itself is well" in world.text and "from the top" not in world.text
    world.cloud.all_used()


def test_alarms_whose_mails_are_switched_off_are_not_well(world):
    """After a planned stop somebody forgets them, and from then on nobody hears of a dead alert path (DEPLOY.md 3.1)."""
    world.cloud.signed_in("deployer")
    expect_host(world)
    _online(world)
    _subscriptions(world, CONFIRMED)
    _watch(world, WATCH_CONFIRMED)
    _alarms(world, *HOST_OK, *_watchers("OK", enabled=False))
    assert world.tool("status") == 1
    line = one(world, "missing", "switched off")
    assert f"cloudwatch enable-alarm-actions --alarm-names {' '.join(sorted(WATCHERS))}" in line and '--profile "owner admin"' in line
    assert "The host itself is well" not in world.text


@pytest.mark.parametrize(("alarms", "text"), [([], "the alarms of the host:"), (HOST_OK, "the alarms of the stack watch")])
def test_no_alarm_at_all_is_not_a_good_sign(world, alarms, text):
    world.cloud.signed_in("deployer")
    expect_host(world)
    _online(world)
    _subscriptions(world, CONFIRMED)
    _watch(world, WATCH_CONFIRMED)
    _alarms(world, *alarms)
    assert world.tool("status") == 1
    assert one(world, "missing", text)


def test_no_subscription_at_all_is_missing_too(world):
    world.cloud.signed_in("deployer")
    expect_host(world)
    _online(world)
    _subscriptions(world)
    _watch(world, WATCH_CONFIRMED)
    _alarms(world, *HOST_OK)
    world.tool("status")
    assert one(world, "missing", "mail of the host alarms")


def test_status_without_a_stack_points_to_the_next_command(world):
    world.cloud.signed_in("deployer")
    expect_no_stack(world, "deployer", "solace-staging")
    _watch(world)
    _alarms(world)
    assert world.tool("status") == 1
    assert "stack host --plan" in world.text and "Traceback" not in world.text


@pytest.mark.parametrize(("production", "verified", "states"), [(True, True, ("ready", "ready")), (False, False, ("missing", "missing"))])
def test_the_mail_service_is_judged_by_its_sandbox_and_its_domain(world, production, verified, states):
    from deploy.aws import preflight

    world.cloud.signed_in("deployer")
    ses = world.cloud.on("deployer", "ses")
    ses.add_response("get_email_identity", {"IdentityType": "DOMAIN", "VerifiedForSendingStatus": verified, "DkimAttributes": {
        "SigningEnabled": True, "Status": "SUCCESS" if verified else "PENDING"}}, {"EmailIdentity": "app.example.com"})
    ses.add_response("get_account", {"ProductionAccessEnabled": production, "SendingEnabled": True})
    found = preflight.mail_service(world.app())
    assert [p.state for p in found] == list(states) and all(p.item == "X-03" for p in found)
    if not production:
        assert "sandbox" in found[1].text and "verified mailboxes" in found[1].text and "PENDING" in found[0].text


def test_a_refused_read_is_not_checked_and_the_reason_is_the_grant(world):
    world.cloud.signed_in("deployer")
    world.cloud.on("deployer", "ses").add_client_error("get_email_identity", "AccessDeniedException", "no")
    world.tool("preflight", "--for", "pilot")
    assert "check-grant" in one(world, "not checked", "ses:GetEmailIdentity")


def test_the_gate_stage_asks_the_gates_own_preflight(world, monkeypatch):
    from scripts.test import release_gate

    asked = []

    def own(clients, stack):
        asked.append((clients.who, stack))
        raise release_gate._Stop("simulate_principal_policy s3:PutObject implicitDeny")

    monkeypatch.setattr(release_gate, "_preflight", own)
    world.cloud.signed_in("deployer")
    world.tool("preflight", "--for", "gate")
    assert asked == [("deployer", "solace-staging")]
    line = one(world, "missing", "release gate")
    assert "s3:PutObject implicitDeny" in line and "X-01" in line


def test_the_gates_own_preflight_works_with_the_clients_of_the_tool(world):
    """Not one stub in between: a call of the gate that the list of the tool does not have would be a "missing" here."""
    world.cloud.signed_in("deployer", "deployer")
    expect_host(world)
    _online(world)
    for actions in (["ssm:SendCommand"], ["ssm:SendCommand"], ["ssm:GetCommandInvocation"], ["s3:PutObject", "s3:GetObject"],
                    ["s3:GetObject"], ["s3:ListBucket"]):
        world.cloud.on("deployer", "iam").add_response("simulate_principal_policy", {"EvaluationResults": [
            {"EvalActionName": action, "EvalDecision": "allowed"} for action in actions]})
    from deploy.aws import preflight

    (point,) = preflight.gate(world.app())
    world.cloud.all_used()
    assert point.state == "ready" and point.item == "X-01"


@pytest.mark.parametrize(("subnet", "state"), [
    ({"VpcId": "vpc-07664ce966d106387", "MapPublicIpOnLaunch": True}, "ready"),
    ({"VpcId": "vpc-07664ce966d106387", "MapPublicIpOnLaunch": False}, "missing"),
    ({"VpcId": "vpc-0fffffffffffffff0", "MapPublicIpOnLaunch": True}, "missing")])
def test_the_subnet_must_be_a_public_one_of_the_default_network(world, subnet, state):
    from deploy.aws import preflight

    world.cloud.signed_in("deployer")
    world.cloud.on("deployer", "ec2").add_response("describe_subnets", {"Subnets": [{"SubnetId": setup.SETTINGS["subnet_id"], **subnet}]},
                                                   {"SubnetIds": [setup.SETTINGS["subnet_id"]]})
    (point,) = preflight.subnet(world.app())
    assert point.state == state


@pytest.mark.parametrize(("model", "arns", "state"), [
    ("us.anthropic.synthetic-model-v1:0", setup.SETTINGS["bedrock_model_arns"], "missing"),       # one Region is not listed
    ("us.anthropic.synthetic-model-v1:0", [setup._profile("us.anthropic.synthetic-model-v1:0")["inferenceProfileArn"],
                                           *[m["modelArn"] for m in setup._profile("us.anthropic.synthetic-model-v1:0")["models"]]], "ready"),
    ("anthropic.synthetic-model-v1:0", setup.SETTINGS["bedrock_model_arns"][1:], "ready"),
    ("anthropic.unknown-v1:0", setup.SETTINGS["bedrock_model_arns"], "missing"),
    ("", [], "missing")])
def test_the_chosen_model_must_be_offered_with_every_region_that_it_uses(world, model, arns, state):
    from deploy.aws import preflight

    world.settings(bedrock_model_id=model, bedrock_model_arns=arns)
    if model:
        world.cloud.signed_in("deployer")
        setup._expect_models(world)
    (point,) = preflight.model(world.app())
    assert point.state == state and point.item == "X-08"


def test_the_names_of_the_host_must_point_to_its_address(world):
    from deploy.aws import preflight

    world.cloud.signed_in("deployer")
    expect_host(world)
    names = [f"{part}app.example.com" for part in ("", "api.", "auth.", "grafana.", "jaeger.")]
    world.names = dict.fromkeys(names, ["192.0.2.10"])
    assert preflight.dns(world.app())[0].state == "ready"
    world.cloud.signed_in("deployer")
    expect_host(world)
    world.names["auth.app.example.com"] = ["192.0.2.99"]
    del world.names["grafana.app.example.com"]
    (point,) = preflight.dns(world.app())
    assert point.state == "missing" and "auth.app.example.com" in point.text and "grafana.app.example.com" in point.text
    assert "api.app.example.com" not in point.text


def test_both_mails_are_looked_at_and_the_watch_alarms_only_when_the_product_runs():
    from deploy.aws import preflight

    for stage in ("gate", "start", "pilot"):
        assert {preflight.alarm_mail, preflight.watch_mail} <= set(preflight.STAGES[stage]), stage
    assert [stage for stage, checks in preflight.STAGES.items() if preflight.all_alarms in checks] == ["pilot"]


def test_the_gate_point_shows_how_to_start_it_and_how_long(world, monkeypatch):
    from deploy.aws import preflight
    from scripts.test import release_gate

    monkeypatch.setattr(release_gate, "_preflight", lambda *_: (INSTANCE, "bucket"))
    world.settings(deployer_profile="my deployer")
    world.cloud.signed_in("deployer")
    (point,) = preflight.gate(world.app())
    assert point.state == "ready" and f"up to {release_gate.TIMEOUT_HOURS} hours" in point.text
    assert '.\\scripts\\test\\release_gate.ps1 -Rev COMMIT -Environment production -AwsProfile "my deployer"' in point.text
    assert "Set-ExecutionPolicy -Scope Process Bypass" in point.text and "does not run" in point.text


def test_ship_needs_the_password_of_the_alert_relay(world, monkeypatch):
    from deploy import render_secrets
    from deploy.aws import preflight

    monkeypatch.setattr(render_secrets, "main", lambda argv: 0)
    (world.root / "deploy/secrets").mkdir(parents=True)
    path = world.root / "deploy/secrets/staging.sops.yaml"
    path.write_text("OTHER: ENC[x]\n", encoding="utf-8")
    (point,) = preflight.encrypted_file(world.app())
    assert point.state == "missing" and "ALERTMANAGER_SMTP_PASSWORD" in point.text
    path.write_text(setup.ENCRYPTED, encoding="utf-8")
    assert preflight.encrypted_file(world.app())[0].state == "ready"


def test_every_name_that_caddy_serves_is_checked():
    from deploy.aws import preflight

    text = "\n".join(p.read_text(encoding="utf-8") for p in REPO.rglob("Caddyfile") if ".venv" not in p.parts)
    served = set(re.findall(r"^(?:https?://)?([a-z]+)\.\{\$DOMAIN", text, re.M))
    assert served and served <= set(preflight.HOST_NAMES)


def test_people_and_agreements_are_never_ready(world):
    from deploy.aws import preflight

    found = preflight.people(world.app())
    assert {p.state for p in found} == {"not checked"}
    assert {"X-05", "X-06"} <= {p.item for p in found} and any("cohort" in p.text for p in found)


def _summary(**changes):
    runs = [{"run": n, "tests": 10, "failures": 0, "errors": 0, "skipped": 1, "unexcused": 0} for n in (1, 2)]
    return {"rev": setup.REV, "environment": "production", "label": "GATE", "ok": True, "failed": [], "runs": runs, **changes}


@pytest.mark.parametrize(("summary", "state"), [
    (None, "missing"), (_summary(), "ready"), (_summary(label="REHEARSAL"), "missing"), (_summary(ok=False), "missing"),
    (_summary(environment="staging"), "missing"), (_summary(rev="f" * 40), "missing")])
def test_a_gate_result_counts_only_when_the_gate_would_count_it(world, summary, state):
    from deploy.aws import preflight

    if summary:
        folder = world.home / "solace-release" / setup.REV / "command"
        folder.mkdir(parents=True)
        (folder / "summary.json").write_text(json.dumps(summary), encoding="utf-8")
    (point,) = preflight.gate_result(world.app())
    assert point.state == state
    if state == "ready":                                        # which commit goes live is for a person to compare
        assert setup.REV in point.text and "compare" in point.text


# --------------------------------------------------------------------------- the session


def _preferences(world, inputs=None, content=None):
    ssm = world.cloud.on("deployer", "ssm")
    asked = {"Name": "SSM-SessionManagerRunShell", "DocumentFormat": "JSON"}
    if inputs is None and content is None:
        ssm.add_client_error("get_document", "InvalidDocument", "none", expected_params=asked)
    else:
        ssm.add_response("get_document", {"Content": content or json.dumps({"schemaVersion": "1.0", "inputs": inputs})}, asked)


@pytest.mark.parametrize("inputs", [None, {}, {"s3BucketName": "", "cloudWatchLogGroupName": "", "idleSessionTimeout": "20"}])
def test_a_session_opens_when_nothing_records_it(world, inputs):
    world.cloud.signed_in("deployer")
    expect_host(world)
    _preferences(world, inputs)
    assert world.tool("session") == 0
    world.cloud.all_used()
    argv, piped = world.ran[-1]
    assert argv == ["/bin/aws", "ssm", "start-session", "--target", INSTANCE, "--profile", "medcodex-local", "--region", "us-east-1"]
    assert piped is None and "sudo -i" in world.text


@pytest.mark.parametrize("found", [
    {"inputs": {"s3BucketName": "logs", "cloudWatchLogGroupName": ""}}, {"inputs": {"s3BucketName": "", "cloudWatchLogGroupName": "log"}},
    {"inputs": {"cloudWatchLogGroupName": "{{group}}"}}, {"content": "schemaVersion: '1.0'"}, {"content": "[]"},
    {"content": '{"schemaVersion": "1.0"}'}])
def test_a_session_that_is_recorded_or_cannot_be_judged_does_not_open(world, found):
    world.cloud.signed_in("deployer")
    expect_host(world)
    _preferences(world, **found)
    assert world.tool("session") == 3
    assert "log" in world.text and world.ran == []


def test_a_session_does_not_open_when_the_preferences_may_not_be_read(world):
    world.cloud.signed_in("deployer")
    expect_host(world)
    world.cloud.on("deployer", "ssm").add_client_error("get_document", "AccessDeniedException", "no")
    assert world.tool("session") == 3
    assert "ssm:GetDocument" in world.text and world.ran == []


def test_a_session_opens_on_an_instance_only(world):
    """The AWS CLI gets the id as an argument, and its own call is not guarded by the clients of the tool."""
    world.cloud.signed_in("deployer")
    expect_host(world, outputs={**setup.OUTPUTS, "InstanceId": "--endpoint-url=x"})
    _preferences(world)
    assert world.tool("session") == 3
    assert world.ran == []


def test_ctrl_c_in_a_session_belongs_to_the_host(world):
    """The key that stops a command on the host must not end the tool."""
    import signal

    seen = []
    world.answers.insert(0, (lambda argv: "start-session" in argv, lambda *_: seen.append(signal.getsignal(signal.SIGINT)) or done()))
    before = signal.getsignal(signal.SIGINT)
    world.cloud.signed_in("deployer")
    expect_host(world)
    _preferences(world)
    assert world.tool("session") == 0
    # a function and not SIG_IGN, which the AWS CLI would inherit
    assert callable(seen[0]) and seen[0] not in (before, signal.SIG_IGN) and signal.getsignal(signal.SIGINT) is before
