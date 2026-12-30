"""WS-03.F10: the owner's way through the order of DEPLOY.md, with the real tool and stubbed clients.

First with the settings file as `init` makes it, then with a filled one: every command of the 15 steps in its order, each without its
flag and then with it. Step 14 is walked too, with the settings of production. Nothing reaches AWS. The stubs and the synthetic settings are those of test_aws_setup.py.
"""
from __future__ import annotations

import importlib.util
import json
import re
import sys
from pathlib import Path

import pytest

_spec = importlib.util.spec_from_file_location("aws_preflight_world", Path(__file__).with_name("test_aws_preflight.py"))
checks = importlib.util.module_from_spec(_spec)
sys.modules["aws_preflight_world"] = checks
_spec.loader.exec_module(checks)
setup = checks.setup

CHANGE_SET, REV, WHEN, WATCH, HOST, INSTANCE = setup.CHANGE_SET, setup.REV, setup.WHEN, setup.WATCH, "solace-staging", setup.INSTANCE
COMMANDS = {     # of the whole tool, as somebody would try them in any order
    "stack grant", "stack mail", "stack host", "stack watch", "replace-host", "check-grant", "models", "models --try x", "smtp-credentials",
    f"ship --rev {REV}", "session", "status", "secrets-shell", *(f"preflight --for {s}" for s in ("grant", "mail", "host", "gate", "ship", "start", "pilot")),
    *(f"{c} --plan" for c in ("stack grant", "stack mail", "stack host", "stack watch", "replace-host")), "smtp-credentials --apply"}


class Walk:
    """Types commands and keeps what the screen shows."""

    def __init__(self, world) -> None:
        self.world, self.shown = world, []

    def type(self, command: str, code: int = 0) -> str:
        ended = self.world.tool(*command.split())
        self.shown.append((command, self.world.text))
        assert ended == code, f"{command}: {self.world.text}"
        self.world.cloud.all_used()
        return self.world.text


def _filled_world(tmp_path, monkeypatch):
    from deploy import render_secrets
    from scripts.test import release_gate

    world = setup.World(tmp_path)
    (world.root / "deploy/secrets").mkdir(parents=True)
    (world.root / "deploy/secrets/escrow-recipients.txt").write_text("\n".join(checks.AGE) + "\n", encoding="utf-8")
    monkeypatch.setattr(render_secrets, "main", lambda argv: 0)              # the real check has its own tests, and the file here is a stand-in
    monkeypatch.setattr(release_gate, "_preflight", lambda *_: (INSTANCE, setup.BUCKET))

    def archive(argv, _options):
        Path(argv[argv.index("-o") + 1]).write_bytes(b"zip of the commit")
        return setup.done()

    world.answers += [(lambda argv: argv[1:] == ["--version"], setup.done(out=b"aws-cli/2.31.0 Python/3.13 Windows/11")),
                      (lambda argv: "cat-file" in argv, setup.done(out=b"commit\n")),
                      (lambda argv: "rev-parse" in argv or "hash-object" in argv, setup.done(out=b"b" * 40 + b"\n")),
                      (lambda argv: "archive" in argv, archive)]
    names = ("", "api.", "auth.", "grafana.", "jaeger.")
    world.names = {f"{part}app.example.com": ["192.0.2.10"] for part in names}
    return world


def _stack(world, who, name, key, changes, *, live=None, outputs=()):
    """The answers of AWS for ``--plan`` and then ``--execute`` of one stack."""
    cfn = world.cloud.on(who, "cfn")
    done = setup._stack_answer("CREATE_COMPLETE" if live is None else "UPDATE_COMPLETE", name)
    done["Stacks"][0].update(Outputs=[{"OutputKey": k, "OutputValue": v} for k, v in outputs], LastUpdatedTime=WHEN)

    def plan():
        world.cloud.signed_in(who)
        if live:
            live()
        else:
            setup.expect_no_stack(world, who, name)
        if key == "grant":
            setup.expect_grant_checks(world)
        setup.expect_change_set(world, who, name, changes, kind="UPDATE" if live else "CREATE")

    def run(before_the_start=lambda: None):
        world.cloud.signed_in(who)
        if live:
            live()
        else:
            setup.expect_no_stack(world, who, name, listed=True)
        if key == "grant":
            world.cloud.on("admin", "iam").add_response("list_roles", {"Roles": [], "IsTruncated": False})
        setup.expect_change_set(world, who, name, changes, created=False)
        before_the_start()
        cfn.add_response("execute_change_set", {})
        cfn.add_response("describe_stacks", done)
    return plan, run


def _status(world, *, watch="OK", made=True, mails=True, environment="staging"):
    world.cloud.signed_in("deployer")
    setup.expect_host(world, environment=environment)
    checks._online(world)
    checks._subscriptions(world, checks.CONFIRMED)
    checks._watch(world, *([checks.WATCH_CONFIRMED] if made else []))
    checks._alarms(world, *checks.HOST_OK, *(checks._watchers(watch, mails) if made else []))


def _session(world, environment="staging"):
    world.cloud.signed_in("deployer")
    setup.expect_host(world, environment=environment)
    world.cloud.on("deployer", "ssm").add_client_error("get_document", "InvalidDocument", "none")


def _mail_service(world):
    ses = world.cloud.on("deployer", "ses")
    ses.add_response("get_email_identity", {"IdentityType": "DOMAIN", "VerifiedForSendingStatus": True, "DkimAttributes": {
        "SigningEnabled": True, "Status": "SUCCESS"}})
    ses.add_response("get_account", {"ProductionAccessEnabled": True, "SendingEnabled": True})


def _live(world, owner) -> None:
    """Step 14, after the teardown, which is typed by hand: steps 6 and 8 to 12 once more. The files of staging stay where they are, the mail user has the
    key of staging already, and the mails of the watcher are off."""
    change, live = setup.change, {"environment": "production"}
    world.settings(**live)
    # step 6
    plan, run = _stack(world, "deployer", HOST, "host", [change("Instance", "Add", kind="AWS::EC2::Instance"), change("DataVolume", "Add", kind="AWS::EC2::Volume")],
                       outputs=setup.OUTPUTS.items())
    owner.type("stack host")
    plan()
    owner.type("stack host --plan")
    run()
    owner.type(f"stack host --execute {CHANGE_SET}")
    _status(world, watch="ALARM", mails=False, **live)
    owner.type("status", 1)                                     # the mails of the watcher stay off until step 12
    # step 9
    owner.type("secrets-shell")
    (world.root / "deploy/secrets/production.sops.yaml").write_text(setup.ENCRYPTED, encoding="utf-8")
    (world.home / "solace-keys/production.agekey").write_text("synthetic\n", encoding="utf-8")
    owner.type("smtp-credentials")
    world.cloud.signed_in("admin")
    setup._expect_keys(world, "AKIA" + "STAGING0" * 2)
    setup._expect_new_key(world)
    owner.type("smtp-credentials --apply")
    # step 8, for the commit with that file
    _status(world, watch="ALARM", mails=False, **live)
    owner.type("preflight --for gate")
    # step 10
    world.cloud.signed_in("deployer")
    setup.expect_host(world, **live)
    checks._online(world)
    owner.type("preflight --for ship")
    owner.type(f"ship --rev {REV}")
    setup._expect_shipping(world, output="The code is in /opt/solace.", **live)
    owner.type(f"ship --rev {REV} --apply")
    # step 11
    _session(world, **live)
    checks._online(world)
    checks._subscriptions(world, checks.CONFIRMED)
    checks._watch(world, checks.WATCH_CONFIRMED)
    _mail_service(world)
    owner.type("preflight --for start")
    _session(world, **live)
    owner.type("session")
    # step 12
    _status(world, mails=False, **live)
    owner.type("status", 1)
    _status(world, **live)
    owner.type("status")


def walk(world) -> Walk:
    """Steps 2 to 15. Between them the owner reads mails, types on the host, and waits."""
    owner = Walk(world)
    change = setup.change
    # step 2
    owner.type("init")
    world.settings(deployer_profile="medcodex-local", bedrock_model_id="", bedrock_model_arns=[], bedrock_effort="")
    # step 3
    plan, run = _stack(world, "admin", "solace-grant", "grant", [change(n, "Add", kind="AWS::IAM::ManagedPolicy") for n in (
        "Boundary", "RolesPolicy", "DeployerPolicy", "HostPolicy")])
    owner.type("stack grant")
    plan()
    owner.type("stack grant --plan")
    run()
    owner.type(f"stack grant --execute {CHANGE_SET}")
    world.cloud.signed_in("deployer")
    setup.expect_simulation(world)
    owner.type("check-grant")
    # step 4
    plan, run = _stack(world, "admin", "solace-mail", "mail", [change("MailIdentity", "Add", kind="AWS::SES::EmailIdentity"),
                                                               change("MailSender", "Add", kind="AWS::IAM::User")],
                       outputs=[*((f"DkimRecord{n}", f"example{n}._domainkey.app.example.com CNAME example{n}.dkim.amazonses.com") for n in (1, 2, 3)),
                                ("MailSenderUser", "solace-staging-mail-sender"), ("SmtpHost", "email-smtp.us-east-1.amazonaws.com")])
    owner.type("stack mail")
    plan()
    owner.type("stack mail --plan")
    run()
    owner.type(f"stack mail --execute {CHANGE_SET}")
    # step 5
    model = setup.PROFILE_ID
    world.cloud.signed_in("deployer")
    setup._expect_models(world)
    owner.type("models")
    world.cloud.signed_in("deployer")
    setup._expect_foundation_models(world).add_response("get_inference_profile", setup._profile(model))
    owner.type(f"models --profile-id {model}")
    arns = [setup._profile(model)["inferenceProfileArn"], *(row["modelArn"] for row in setup._profile(model)["models"])]
    world.settings(deployer_profile="medcodex-local", bedrock_model_id=model, bedrock_model_arns=arns, bedrock_effort="")
    owner.type(f"models --try {model}")
    world.cloud.signed_in("admin")
    setup._answers(world, ("end_turn", 900), ("end_turn", 2100), ("end_turn", 2600), ("end_turn", 2900), effort="")
    owner.type(f"models --try {model} --apply", 1)              # it thinks too long for the safety assessor
    world.settings(deployer_profile="medcodex-local", bedrock_model_id=model, bedrock_model_arns=arns)
    world.cloud.signed_in("admin")
    setup._answers(world, ("end_turn", 600), ("end_turn", 900), ("end_turn", 1100), ("end_turn", 1300))
    owner.type(f"models --try {model} --apply")
    # step 6
    plan, run = _stack(world, "deployer", HOST, "host", [change("Instance", "Add", kind="AWS::EC2::Instance"), change("DataVolume", "Add", kind="AWS::EC2::Volume")],
                       outputs=setup.OUTPUTS.items())
    owner.type("stack host")
    plan()
    owner.type("stack host --plan")
    run()
    owner.type(f"stack host --execute {CHANGE_SET}")
    _status(world, made=False)
    owner.type("status", 1)                                     # the host is well, and the watcher comes next
    # step 7
    plan, run = _stack(world, "admin", WATCH, "watch", [change("AlertPathAlarm", "Add", kind="AWS::CloudWatch::Alarm"), change("MonthlyBudget", "Add", kind="AWS::Budgets::Budget")],
                       outputs=[("WatchTopicArn", checks.WATCH_TOPIC), ("BudgetName", f"{WATCH}-monthly")])
    owner.type("stack watch")
    plan()
    owner.type("stack watch --plan")
    run()
    owner.type(f"stack watch --execute {CHANGE_SET}")
    # step 8
    _status(world, watch="ALARM")
    owner.type("preflight --for gate")
    # step 9
    owner.type("secrets-shell")
    (world.root / "deploy/secrets/staging.sops.yaml").write_text(setup.ENCRYPTED, encoding="utf-8")
    (world.home / "solace-keys/staging.agekey").write_text("synthetic\n", encoding="utf-8")
    owner.type("smtp-credentials")
    world.cloud.signed_in("admin")
    setup._expect_keys(world)
    setup._expect_new_key(world)
    owner.type("smtp-credentials --apply")
    # step 10
    world.cloud.signed_in("deployer")
    setup.expect_host(world)
    checks._online(world)
    owner.type("preflight --for ship")
    owner.type(f"ship --rev {REV}")
    setup._expect_shipping(world, output="The code is in /opt/solace.")
    owner.type(f"ship --rev {REV} --apply")
    # step 11
    _session(world)
    checks._online(world)
    checks._subscriptions(world, checks.CONFIRMED)
    checks._watch(world, checks.WATCH_CONFIRMED)
    _mail_service(world)
    owner.type("preflight --for start")
    _session(world)
    owner.type("session")
    # step 12
    _status(world)
    owner.type("status")
    # step 13
    replaced = [change("Instance", replacement="True", kind="AWS::EC2::Instance"),
                change("DataVolume", replacement="Conditional", because=setup.ZONE_ONLY, kind="AWS::EC2::Volume")]
    plan, run = _stack(world, "deployer", HOST, "replace-host", replaced, live=lambda: setup.expect_host(world), outputs=setup.OUTPUTS.items())
    owner.type("replace-host")
    plan()
    owner.type("replace-host --plan")

    def stopped():
        setup.expect_instance(world, "stopped")
        setup._expect_volume(world, setup._volume("in-use", INSTANCE))
        ec2 = world.cloud.on("deployer", "ec2")
        ec2.add_response("detach_volume", {"State": "detaching"})
        ec2.add_response("describe_volumes", setup._volume("available"))
    run(stopped)
    owner.type(f"replace-host --execute {CHANGE_SET}")
    _live(world, owner)
    # step 15, with the result of the gate for the commit that goes live
    summary = world.home / "solace-release" / REV / "command" / "summary.json"
    summary.parent.mkdir(parents=True)
    summary.write_text(json.dumps(checks._summary()), encoding="utf-8")
    world.cloud.signed_in("deployer")
    setup.expect_host(world, environment="production")
    checks._alarms(world, *checks.HOST_OK, *checks._watchers("OK"))
    checks._subscriptions(world, checks.CONFIRMED)
    checks._watch(world, checks.WATCH_CONFIRMED)
    _mail_service(world)
    setup._expect_models(world)
    owner.type("preflight --for pilot", 1)                      # what only people can say stays open
    return owner


@pytest.fixture
def filled(tmp_path, monkeypatch):
    return _filled_world(tmp_path, monkeypatch)


def test_with_the_file_that_init_makes_every_command_says_what_is_missing(tmp_path):
    world = setup.World(tmp_path)

    def no_profile(who, profile):
        from deploy.aws import calls

        assert (who, profile) == ("deployer", "medcodex-local")               # the one profile whose name the file has
        raise calls.AwsError("ProfileNotFound", "", "the sign-in", who, profile)

    world.cloud.connect = no_profile
    assert world.tool("init") == 0
    for command in sorted(COMMANDS):
        code = world.tool(*command.split())
        assert code in (1, 3) or command == "secrets-shell", command          # `secrets-shell` needs only the environment, which is filled in
        assert "Traceback" not in world.text and "unexpected" not in world.text, command
        assert command == "secrets-shell" or re.search(r"line \d+:? \w+", world.text) or re.search(r"Make it first|aws configure", world.text), f"{command}: {world.text}"


def test_the_owner_gets_through_the_order_and_every_next_command_was_shown_before(filled):
    owner = walk(filled)
    assert len(owner.shown) > 33
    order = (setup.REPO / setup.AWS / "DEPLOY.md").read_text(encoding="utf-8").split("\n## ", 2)[1]
    known = " ".join(re.findall(r"`([^`]+)`", "\n".join(line for line in order.splitlines() if line.startswith("|"))))

    def plain(text):
        return re.sub(r"<commit>|COMMIT\b", REV, re.sub(r"<id>|\bID\b", setup.PROFILE_ID, text))
    guessed, before = [], known
    for command, text in owner.shown:
        if not re.search(rf"(?<![\w-]){re.escape(command)}(?![\w-])", plain(before)):
            guessed.append(command)
        before += "\n" + text
    assert guessed == []


def test_no_screen_of_the_way_shows_a_secret_or_a_mailbox(filled):
    screens = "\n".join(text for _, text in walk(filled).shown)
    assert "STOP" not in screens and "Traceback" not in screens and screens.isascii()
    assert not [mail for mail in setup.MAILBOXES if mail in screens]
    setup._nothing_leaked(filled)
    # each step that uses the admin profile says so
    assert screens.count("This step uses your admin profile") >= 9


def test_no_screen_is_too_long_to_read_at_once(filled):
    """The rows of a plan and the outputs of a stack aside: a person reads the end of it and types the next command."""
    long = {command: len(text.splitlines()) for command, text in walk(filled).shown if len(text.splitlines()) > 30}
    assert long == {}


# --------------------------------------------------------------------------- what the walk stumbled over


def test_one_missing_profile_is_explained_once(tmp_path):
    """The first preflight of a new computer: ten points wait for the same sign-in, and the reason fills the screen."""
    world = setup.World(tmp_path)

    def no_profile(who, profile):
        from deploy.aws import calls

        raise calls.AwsError("ProfileNotFound", "", "the sign-in", who, profile)

    world.cloud.connect = no_profile
    assert world.tool("init") == 0
    assert world.tool("preflight") == 1
    assert world.text.count("aws configure sso --profile") == 1
    assert world.text.count('for the same reason as "deployer sign in" above') > 5
    assert not [line for line in world.text.splitlines() if "only people can say it" in line and "same reason" in line]


def test_the_way_from_the_encrypted_file_to_a_commit_is_shown(filled):
    """The creation rule and the list of the custodians belong to the file: without them the next change of a secret fails."""
    shown = walk(filled).shown
    for command in ("secrets-shell", "smtp-credentials --apply"):
        texts = [text for typed, text in shown if typed == command]
        for text, environment in zip(texts, ("staging", "production"), strict=True):
            steps = [text.index(part) for part in ("git add deploy/secrets", f'git commit -m "Secrets of {environment}"', "git log -1", "preflight --for ship")]
            assert steps == sorted(steps), command


def test_the_second_time_every_screen_is_about_production(filled):
    """Step 14: whoever copies a line for staging there changes the wrong file, or the wrong key goes to the pilot."""
    owner = walk(filled)
    second = [command for command, _ in owner.shown].index("replace-host --execute " + CHANGE_SET) + 1
    texts = dict(owner.shown[second:-1])
    assert len(texts) > 12
    wrong = r"staging\.sops|staging\.agekey|staging\.env|of staging|(?<!the )environment staging"
    assert [(command, line) for command, text in texts.items() for line in text.splitlines() if re.search(wrong, line)] == []
    assert "production.agekey" in texts["secrets-shell"] and "production.sops.yaml" in texts["smtp-credentials"]
    # the login that staging had is named, so that it does not stay good for ever
    assert "AKIA" + "STAGING0" * 2 in texts["smtp-credentials --apply"]
    # both files are there, and what was sent to the host belongs to production
    assert {p.name for p in (filled.root / "deploy/secrets").glob("*.sops.yaml")} == {"staging.sops.yaml", "production.sops.yaml"}
    assert (filled.home / "solace-release" / f"{REV}-production.env").is_file()


@pytest.mark.parametrize("sent,last,before", [
    ((), None, None), (((REV, "Success"),), REV, None), (((REV, "Success"), ("b" * 40, "Success")), "b" * 40, REV),
    (((REV, "Success"), ("b" * 40, "Failed")), REV, None), (((REV, "Success"), (REV, "Success")), REV, None),
], ids=["never", "one", "two", "the-second-failed", "twice"])
def test_a_new_host_is_sent_the_last_commit_that_arrived_and_the_owner_hears_of_a_rollback(filled, sent, last, before):
    """The settings file of a ship is written before anything is sent, and a rollback on the host leaves no trace here."""
    filled.settings()
    (filled.root / "deploy/secrets/staging.sops.yaml").write_text(setup.ENCRYPTED, encoding="utf-8")
    for rev, status in sent:
        setup._expect_shipping(filled, status=status)
        assert filled.tool("ship", "--rev", rev, "--apply") == (0 if status == "Success" else 1)
    from deploy.aws import stacks

    app = filled.app()
    filled.lines.clear()
    stacks._say_after(app, stacks.STACKS["host"], replace=True, restarts=False, update=True)
    line, = (one for one in filled.text.splitlines() if "ship --rev" in one)
    assert f"ship --rev {last or 'COMMIT'} --apply" in line and ("rolled back" in line) and "failed" in line
    assert re.findall(r"the one before it was (\w+)", line) == ([before] if before else [])
    assert last or "git log" in line

def test_a_new_host_is_sent_the_commit_that_the_old_one_had(filled):
    shown = dict(walk(filled).shown)
    assert f"ship --rev {REV} --apply" in shown[f"replace-host --execute {CHANGE_SET}"]


def test_the_session_shows_the_three_commands_for_a_start(filled):
    text = dict(walk(filled).shown)["session"]
    steps = [text.index(part) for part in ("sudo -i", "bash /opt/solace/deploy/host/solace-host.sh unlock", "first-start", "check")]
    assert steps == sorted(steps)


def test_the_commands_for_the_host_name_what_they_need_there(filled):
    """Without the exports of 6.5 compose knows neither the settings nor the backup."""
    assert "DEPLOY.md, section 6.5" in dict(walk(filled).shown)["replace-host --plan"]


def test_a_model_that_is_too_slow_with_low_already_is_not_told_to_use_low(filled):
    filled.settings(bedrock_effort="low")
    filled.cloud.signed_in("admin")
    setup._answers(filled, *[("end_turn", 20000)] * 4)
    assert filled.tool("models", "--try", setup.PROFILE_ID, "--apply") == 1
    assert "Write low" not in filled.text and "bedrock_effort is low already" in filled.text
