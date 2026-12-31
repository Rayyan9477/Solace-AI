"""The owner's AWS tool, ``python -m deploy.aws`` (WS-03.F9): settings, the list of calls, stacks, secrets and shipping.

No AWS endpoint, no container and no profile is used: every client is stubbed with botocore's own models, and ``docker``,
``git`` and ``aws`` are recorded. The templates and the policies are the files of infrastructure/aws-staging (WS-03.F10).
"""
from __future__ import annotations

import ast
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path, PureWindowsPath

import boto3
import pytest
import yaml
from botocore import UNSIGNED
from botocore.config import Config
from botocore.exceptions import ReadTimeoutError
from botocore.stub import ANY, Stubber

from tests.deploy.aws_policy_eval import decide

REPO = Path(__file__).resolve().parents[2]
AWS = "infrastructure/aws-staging"
ACCOUNT = "253025918446"
DEPLOYER_ARN = f"arn:aws:iam::{ACCOUNT}:user/MedCodex-Local"
ADMIN_ARN = f"arn:aws:iam::{ACCOUNT}:user/owner"
BOUNDARY = f"arn:aws:iam::{ACCOUNT}:policy/solace-staging-boundary"
ZONE = "Z0123456789ABC"
INSTANCE, VOLUME, IMAGE = "i-0123456789abcdef0", "vol-0123456789abcdef0", "ami-0123456789abcdef0"
BUCKET, BACKUPS = "solace-staging-artifactbucket-example", "solace-staging-backupbucket-example"
KMS = f"arn:aws:kms:us-east-1:{ACCOUNT}:key/11111111-2222-3333-4444-555555555555"
TOPIC = f"arn:aws:sns:us-east-1:{ACCOUNT}:solace-staging-AlarmTopic-example"
REV = "0123456789abcdef0123456789abcdef01234567"
WHEN = datetime(2026, 12, 27, 12, 0, 0, tzinfo=timezone.utc)
CHANGE_SET = "owner-20261227120000"
WATCH = "solace-staging-watch"
SENTINEL = "SENTINEL-synthetic-secret-access-key-0001"

SETTINGS = {
    "admin_profile": "owner admin", "deployer_profile": "medcodex-local", "environment": "staging",
    "domain": "app.example.com", "hosted_zone_id": ZONE, "subnet_id": "subnet-0123456789abcdef0", "instance_type": "m5.xlarge",
    "on_call_email": "host.alarms@example.com", "certificate_email": "certificates@example.com",
    "crisis_mail_from": "care@app.example.com", "fallback_oncall_email": "clinician@example.com",
    "alert_mail_to": "operations@example.com", "alert_mail_from": "alerts@example.com",
    "alert_relay": "smtp.relay.example.com:587", "alert_relay_user": "relay-login",
    "bedrock_model_id": "us.anthropic.synthetic-model-v1:0",
    "bedrock_model_arns": [f"arn:aws:bedrock:us-east-1:{ACCOUNT}:inference-profile/us.anthropic.synthetic-model-v1:0",
                           "arn:aws:bedrock:us-east-1::foundation-model/anthropic.synthetic-model-v1:0"],
    "bedrock_effort": "low", "llm_for_real_users": "false", "encryption_key_id": "k1", "web_origins": ["https://app.example.com"],
    "monthly_budget_usd": "200",
}
MAILBOXES = [value for value in SETTINGS.values() if isinstance(value, str) and "@" in value]

def aws_file(name: str) -> str:
    return (REPO / AWS / name).read_text(encoding="utf-8")


AWS_FILES = ("solace-staging.yaml", "solace-mail.yaml", "solace-staging-watch.yaml", "solace-staging-boundary.json",
             "solace-staging-roles-policy.json", "solace-staging-deployer-policy.json",
             "solace-staging-deployer-host-policy.json")


# --------------------------------------------------------------------------- the world of a test


class Cloud:
    """Stubbed clients by (who, name). A call that nobody announced raises, and so does a profile that nobody announced."""

    def __init__(self) -> None:
        self.stubs: dict[tuple[str, str], Stubber] = {}
        self.profiles: list[tuple[str, str]] = []
        self.asked: list[str] = []      # what reached a client, as its operation in the API
        self.losses: list[tuple[str, BaseException, list[BaseException]]] = []

    def on(self, who: str, name: str) -> Stubber:
        from deploy.aws import calls

        if (who, name) not in self.stubs:
            client = boto3.client(calls.SERVICES[name], region_name="us-east-1", config=Config(signature_version=UNSIGNED))
            client.meta.events.register("before-parameter-build", lambda model, **_: self.asked.append(model.name))
            self.stubs[who, name] = Stubber(client)
            self.stubs[who, name].activate()
        return self.stubs[who, name]

    def signed_in(self, *who: str, account: str = ACCOUNT, arn: str | None = None) -> None:
        for one in who:
            self.on(one, "sts").add_response("get_caller_identity", {
                "Account": account, "UserId": "x", "Arn": arn or {"deployer": DEPLOYER_ARN, "admin": ADMIN_ARN}[one]})

    def connect(self, who: str, profile: str):
        assert (who, "sts") in self.stubs, f"nobody expected an AWS call with the {who} profile"
        self.profiles.append((who, profile))
        return lambda name: self.on(who, name).client

    def lost(self, who: str, name: str, operation: str, error: BaseException) -> None:
        """The answer to this call gets lost on the way: ``error`` itself comes out of it, and ``all_used`` checks that it did."""
        raised: list[BaseException] = []

        def lose(**_):
            raised.append(error)
            raise error

        client = self.on(who, name).client
        assert callable(getattr(client, operation))
        setattr(client, operation, lose)        # an event handler would run after the Stubber's own, which raises another error
        self.losses.append((operation, error, raised))

    def all_used(self) -> None:
        for stub in self.stubs.values():
            stub.assert_no_pending_responses()
        for operation, error, raised in self.losses:
            assert raised == [error], f"{operation} did not raise {error!r}"


class World:
    """A repository and a home directory whose paths have spaces, one settings file, and a recorder for every program."""

    def __init__(self, base: Path) -> None:
        self.root, self.home = base / "My Repo (one)", base / "Users" / "First Last"
        self.cloud, self.lines, self.ran, self.naps = Cloud(), [], [], []
        self.answers: list = []      # (predicate on argv, answer) - the first that fits
        (self.root / AWS).mkdir(parents=True)
        self.home.mkdir(parents=True)
        for name in AWS_FILES:
            (self.root / AWS / name).write_text(aws_file(name), encoding="utf-8")
        shutil.copy(REPO / AWS / "owner-settings.example.yaml", self.root / AWS)
        self.programs = {"git", "docker", "aws", "session-manager-plugin"}
        self.names: dict[str, list[str]] = {}

    @property
    def settings_file(self) -> Path:
        return self.home / "solace-release" / "owner-settings.yaml"

    def settings(self, **changes) -> None:
        self.settings_file.parent.mkdir(exist_ok=True)
        self.settings_file.write_text(yaml.safe_dump({**SETTINGS, **changes}), encoding="utf-8")

    def run(self, argv, **options):
        argv = [str(part) for part in argv]
        self.ran.append((argv, options.get("input")))
        for fits, answer in self.answers:
            if fits(argv):
                return answer(argv, options) if callable(answer) else answer
        return subprocess.CompletedProcess(argv, 0, b"", b"")

    def app(self):
        from deploy.aws import calls

        return calls.App(root=self.root, home=self.home, connect=self.cloud.connect, runner=self.run,
                         which=lambda name: f"/bin/{name}" if name in self.programs else None,
                         sleep=self.naps.append, out=self.lines.append, now=lambda: WHEN,
                         resolve=lambda name: self.names[name])

    def tool(self, *argv: str) -> int:
        from deploy.aws import __main__ as tool

        self.lines.clear()
        return tool.main(list(argv), app=self.app())

    @property
    def text(self) -> str:
        return "\n".join(str(line) for line in self.lines)


@pytest.fixture
def world(tmp_path):
    made = World(tmp_path)
    made.settings()
    return made


def done(code: int = 0, out: bytes = b"") -> subprocess.CompletedProcess:
    return subprocess.CompletedProcess([], code, out, b"")


# --------------------------------------------------------------------------- the settings file


def test_the_example_explains_every_line_and_holds_no_real_value():
    from deploy.aws import settings

    text = (REPO / AWS / "owner-settings.example.yaml").read_text(encoding="utf-8")
    assert text.isascii()
    lines = text.splitlines()
    names = [line.split(":")[0] for line in lines if re.match(r"[a-z]", line)]
    assert names == [key.name for key in settings.KEYS] and set(names) == set(SETTINGS)
    for number, line in enumerate(lines):
        if re.match(r"[a-z]", line):
            above = lines[number - 1]
            assert above.startswith("# ") or re.match(r"[a-z]", above), f"nothing explains {line}"
    for mail in re.findall(r"[\w.]+@[\w.]+", text):
        assert mail.endswith("example.com")


def test_init_writes_the_example_once_and_never_over_a_filled_file(world):
    world.settings_file.unlink()
    assert world.tool("init") == 0
    assert world.settings_file.read_text(encoding="utf-8") == (
        REPO / AWS / "owner-settings.example.yaml").read_text(encoding="utf-8")
    assert str(world.settings_file) in world.text and "preflight" in world.text
    world.settings_file.write_text("domain: mine.example.com\n", encoding="utf-8")
    assert world.tool("init") == 0
    assert world.settings_file.read_text(encoding="utf-8") == "domain: mine.example.com\n" and "not changed" in world.text


@pytest.mark.parametrize(("line", "expected"), [
    ("instance_type: m5.large", "m5.xlarge"),                       # 8 GB: the stack does not fit
    ("subnet_id: public-one", "subnet-"),
    ("environment: test", "staging or production"),
    ("domain: HTTPS://App.example.com", "small letters"),
    ("deployer_profile: --endpoint-url=x", "profile"),              # it reaches the AWS CLI as an argument
    ("admin_profile: owner@corp.example.com", "without an @"),      # the mask would break every command that names it
    ("on_call_email: nobody", "one mail address"),
    ("alert_relay: email-smtp.us-east-1.amazonaws.com:587", "not Amazon SES"),
    ("alert_relay: smtp.example.com:2465", "587"),
    ("alert_relay_user: \"x\\nLLM_PROVIDER=y\"", "login name"),     # no value may open a second line of the settings file
    ("bedrock_model_arns: ['*']", "arn:aws:bedrock"),
    ("web_origins: ['https://localhost']", "https"),
    ("web_origins: ['*']", "https"),
    ("monthly_budget_usd: lots", "whole number"),
    ("bedrock_effort: a lot", "low, medium, high"),
    ("llm_for_real_users: maybe", "true or false"),
    ("favourite_colour: blue", "no such setting"),
    ("smtp_password: 'hunter2-hunter2'", "secret"),
    ("api_token: ''", "secret"),
    ("domain: {a: b}", "small letters"),
])
def test_a_wrong_line_is_named_by_its_number_with_what_is_expected(world, line, expected):
    name = line.split(":")[0]
    kept = [one for one in yaml.safe_dump(SETTINGS, default_flow_style=None, width=1000).splitlines() if not one.startswith(f"{name}:")]
    world.settings_file.write_text("\n".join(["# mine", line, *kept]) + "\n", encoding="utf-8")
    assert world.tool("stack", "host") == 3
    assert "line 2:" in world.text and expected in world.text and name in world.text
    assert "hunter2" not in world.text and "--endpoint-url" not in world.text


def test_the_wrong_line_of_a_list_is_the_one_that_is_named(world):
    world.settings_file.write_text("web_origins:\n  - https://app.example.com\n  - http://app.example.com\n", encoding="utf-8")
    assert world.tool("stack", "host") == 3
    assert "line 3: web_origins" in world.text


@pytest.mark.parametrize("text", ["domain: app.example.com\n\tenvironment: staging\n", "domain: app.example.com\njust words\n",
                                  "domain: a.example.com\ndomain: b.example.com\n"])
def test_a_line_that_is_no_setting_is_named_too(world, text):
    world.settings_file.write_text(text, encoding="utf-8")
    assert world.tool("stack", "host") == 3
    assert "line 2" in world.text and "Traceback" not in world.text


@pytest.mark.parametrize("value", ["AKIA" + "A" * 16, "AGE-SECRET-" + "KEY-1" + "Q" * 58, "-----BEGIN " + "PRIVATE KEY-----"],
                         ids=["aws", "age", "pem"])  # a report must not hold what the secret scan looks for
def test_a_value_that_looks_like_a_secret_is_refused_and_never_shown(world, value):
    world.settings(alert_relay_user=value)
    assert world.tool("stack", "host") == 3
    assert "secret" in world.text and value not in world.text


def test_a_file_from_a_windows_editor_reads_the_same(world):
    from deploy.aws import settings

    plain = settings.load(world.settings_file)
    data = world.settings_file.read_bytes()
    world.settings_file.write_bytes(b"\xef\xbb\xbf" + data.replace(b"\n", b"\r\n"))
    assert settings.load(world.settings_file) == plain and plain["domain"] == "app.example.com"
    assert plain["web_origins"] == ("https://app.example.com",)


def test_the_sender_of_the_crisis_mails_must_be_in_the_verified_domain(world):
    world.settings(crisis_mail_from="care@other.example.com")
    assert world.tool("stack", "mail") == 3
    assert "crisis_mail_from" in world.text and "domain" in world.text and "care@" not in world.text


def test_an_empty_setting_stops_only_the_command_that_needs_it(world):
    world.settings(subnet_id="", bedrock_model_id="")
    assert world.tool("stack", "mail") == 0
    assert world.tool("stack", "host") == 3
    assert "subnet_id is empty" in world.text and "line " in world.text and "bedrock_model_id" not in world.text
    world.settings(on_call_email="")
    world.tool("stack", "host")
    assert "on_call_email is empty" in world.text and "***" not in world.text      # what is expected is not masked away


def test_no_settings_file_points_to_init(world):
    world.settings_file.unlink()
    assert world.tool("stack", "host") == 3
    assert "init" in world.text and "Traceback" not in world.text


# --------------------------------------------------------------------------- the list of calls


USER = {"aws:username": "MedCodex-Local"}      # IAM puts it into every request of the user; the own sessions go by it


def deployer_policies() -> list:
    return [json.loads(aws_file(name).replace("HOSTEDZONEIDNOTSET", ZONE)) for name in (
        "solace-staging-deployer-policy.json", "solace-staging-deployer-host-policy.json", "solace-staging-roles-policy.json")]


def deployer_may(right) -> str:
    """What IAM says when the deployer asks for this right. Each star of the list stands for one thing."""
    resource = right.resource.replace("hostedzone/*", f"hostedzone/{ZONE}").replace("*", "x1") if right.resource != "*" else "*"
    return decide(deployer_policies(), right.action, resource, USER | dict(right.context))


def test_every_call_with_the_deployer_profile_is_allowed_by_the_policies():
    from deploy.aws import calls

    rights = [r for r in calls.rights() if r.who == "deployer"]
    assert len(rights) > 20
    assert [(deployer_may(r), *r[1:3]) for r in rights if deployer_may(r) != "allowed"] == []


#: what the admin list has and the deployer may do as well: three reads
SHARED = {("cloudformation:DescribeStacks", f"arn:aws:cloudformation:us-east-1:{ACCOUNT}:stack/solace-staging-watch/*"),
          ("iam:GetRole", f"arn:aws:iam::{ACCOUNT}:role/solace-staging-*"), ("route53:GetHostedZone", "arn:aws:route53:::hostedzone/*")}


def test_what_the_deployer_may_not_do_runs_with_the_admin_profile():
    from deploy.aws import calls

    admin = [r for r in calls.rights() if r.who == "admin"]
    assert {(r.action, r.resource) for r in admin if deployer_may(r) == "allowed"} == SHARED
    assert {call.operation for call in calls.CALLS if call.who == "admin" and call.writes} == {
        "create_change_set", "execute_change_set", "create_access_key", "update_access_key", "converse"}
    for right in calls.rights():
        if right.action.startswith("iam:") and right.action != "iam:SimulatePrincipalPolicy":
            assert right.who == "admin", right
        assert right.action not in ("secretsmanager:GetSecretValue", "ssm:GetParameter")


def test_the_guide_names_the_admin_list():
    """The owner reads what their admin profile is used for, before the first command asks for it."""
    from deploy.aws import calls

    guide = aws_file("DEPLOY.md").split("**What your admin profile does.**", 1)[1].split("\n#", 1)[0]
    rows = {command: set(re.findall(r"`([a-z0-9]+:[A-Z]\w+)`", asks)) for command, asks in re.findall(r"^\| `([^|]+)` \| (.+) \|$", guide, re.M)}
    assert set.union(*rows.values()) == {right.action for right in calls.rights() if right.who == "admin"}
    assert {name.split("`")[0].split()[0] for name in rows} == {"stack", "models", "smtp-credentials"}


def _calls_in_the_source() -> set[tuple[str, str]]:
    """Every ``<clients>.<name>.<operation>`` of deploy/aws, with the operation of ``get_paginator("...")``."""
    from deploy.aws import calls

    found = set()
    for path in (REPO / "deploy" / "aws").glob("*.py"):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if (isinstance(node, ast.Attribute) and isinstance(node.value, ast.Attribute) and node.value.attr in calls.SERVICES
                    and isinstance(node.value.value, ast.Name)):
                if node.attr != "get_paginator":
                    found.add((node.value.attr, node.attr))
            if (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "get_paginator"
                    and isinstance(node.func.value, ast.Attribute)):
                assert isinstance(node.args[0], ast.Constant), f"{path.name}: the name of a paginator must stand in the code"
                found.add((node.func.value.attr, node.args[0].value))
    return found


def test_the_list_is_exactly_what_the_code_calls():
    from deploy.aws import calls

    listed = {(call.client, call.operation) for call in calls.CALLS}
    # the AWS CLI opens the session
    assert _calls_in_the_source() == listed - {("cli", "start_session")}


def _commands_in_the_texts() -> list[tuple[str, str]]:
    """Every ``command("...")`` of deploy/aws, with a stand-in for each value and one row for each stack of ``_command_of``."""
    from deploy.aws import stacks

    found = []
    for path in sorted((REPO / "deploy" / "aws").glob("*.py")):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if not (isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "command"):
                continue
            where, (text,) = f"{path.name}:{node.lineno}", node.args
            assert isinstance(text, (ast.Constant, ast.JoinedStr)), f"{where}: the command must stand in the code"
            for key in (*stacks.STACKS, "replace-host"):
                parts = [text] if isinstance(text, ast.Constant) else [
                    part if isinstance(part, ast.Constant) else ast.Constant(
                        stacks._command_of(key) if ast.unparse(part.value) == "_command_of(key)" else "VALUE") for part in text.values]
                found.append((where, "".join(part.value for part in parts)))
    return sorted(set(found))


def test_every_command_that_a_text_names_can_be_typed_as_it_stands():
    """An owner copies the command from the screen, so it must hold every argument that it needs."""
    from deploy.aws import __main__ as tool

    commands, refused = _commands_in_the_texts(), []
    for where, text in commands:
        try:
            tool._parser().parse_args(text.split())
        except SystemExit:
            refused.append(f"{where}: {text}")
    assert refused == []
    assert {text.split()[0] for _, text in commands} >= {"ship", "smtp-credentials", "preflight", "stack", "replace-host", "models"}


def test_boto3_is_used_in_one_place_only():
    for path in (REPO / "deploy" / "aws").glob("*.py"):
        text = path.read_text(encoding="utf-8")
        assert "import boto" not in text or path.name == "calls.py", path.name
        assert "get_secret_value" not in text and "get-secret-value" not in text


def test_a_call_outside_the_list_never_leaves(world):
    from deploy.aws import calls

    world.cloud.signed_in("deployer")
    aws = world.app().aws("deployer", writes=True)
    for wrong in (lambda: aws.iam.create_access_key(UserName="solace-staging-mail-sender"),
                  lambda: aws.cfn.delete_stack(StackName="solace-staging"),
                  lambda: aws.cfn.describe_stacks(StackName="solace-grant"),       # the admin's stack
                  lambda: aws.cfn.create_change_set(StackName="solace-staging-watch", ChangeSetName=CHANGE_SET),
                  lambda: aws.cfn.execute_change_set(StackName="solace-staging-watch", ChangeSetName=CHANGE_SET),
                  lambda: aws.cfn.describe_stacks(),                                # every stack of the account
                  lambda: aws.s3.put_object(Bucket=BACKUPS, Key="artifacts/x.zip", Body=b""),
                  lambda: aws.s3.put_object(Bucket=BUCKET, Key="gate/x", Body=b""),
                  lambda: aws.ssm.send_command(DocumentName="Other", InstanceIds=[INSTANCE]),
                  # a value that only begins like one that is allowed
                  lambda: aws.cfn.describe_stacks(StackName="solace-staging-other"),
                  lambda: aws.cfn.execute_change_set(StackName="solace-staging-watch2", ChangeSetName=CHANGE_SET),
                  lambda: aws.s3.put_object(Bucket=BUCKET, Key="artifacts/a.zip/../x", Body=b""),
                  lambda: aws.s3.put_object(Bucket=f"{BUCKET}/x", Key="artifacts/a.zip", Body=b""),
                  lambda: aws.ssm.get_document(Name="SSM-SessionManagerRunShell2"),
                  lambda: aws.iam.simulate_principal_policy(PolicySourceArn=f"{DEPLOYER_ARN}2", ActionNames=["s3:GetObject"]),
                  lambda: aws.cloudwatch.get_paginator("describe_alarm_history"),
                  lambda: aws.cli.allow("start_session", Target="host")):
        with pytest.raises(calls.NotListed):
            wrong()
    with pytest.raises(AttributeError):
        aws.secretsmanager  # noqa: B018


def test_the_admin_profile_reaches_the_mail_user_only_and_can_switch_no_key_on(world):
    from deploy.aws import calls

    world.cloud.signed_in("admin")
    iam = world.app().aws("admin", writes=True).iam
    for wrong in (lambda: iam.update_access_key(UserName="solace-staging-mail-sender", AccessKeyId=KEY_ID, Status="Active"),
                  lambda: iam.update_access_key(UserName="owner", AccessKeyId=KEY_ID, Status="Inactive"),
                  lambda: iam.create_access_key(UserName="solace-staging-mail-sender2"),
                  lambda: iam.create_access_key()):
        with pytest.raises(calls.NotListed):
            wrong()


def test_a_reading_command_cannot_write(world):
    from deploy.aws import calls

    world.cloud.signed_in("deployer")
    aws = world.app().aws("deployer")
    with pytest.raises(calls.NotListed, match="changes something"):
        aws.cfn.execute_change_set(StackName="solace-staging", ChangeSetName=CHANGE_SET)
    with pytest.raises(calls.NotListed, match="changes something"):
        aws.s3.put_object(Bucket=BUCKET, Key="artifacts/x.zip", Body=b"")


# --------------------------------------------------------------------------- who is signed in, and where


@pytest.fixture
def aws_config(tmp_path, monkeypatch):
    """A profile file of its own. Making a client opens no connection."""
    for name in list(os.environ):
        if name.startswith("AWS_"):
            monkeypatch.delenv(name)
    config = tmp_path / "aws config"
    monkeypatch.setenv("AWS_CONFIG_FILE", str(config))
    monkeypatch.setenv("AWS_SHARED_CREDENTIALS_FILE", str(tmp_path / "none"))
    monkeypatch.setenv("AWS_EC2_METADATA_DISABLED", "true")
    config.write_text("[profile good]\nregion = us-east-1\n[profile blank]\n[profile far]\nregion = eu-west-1\n"
                      "[profile bent]\nendpoint_url = https://example.com\n[profile parts]\nservices = own\n"
                      "[services own]\ns3 =\n  endpoint_url = https://example.com\n", encoding="utf-8")
    return config


def test_a_profile_without_or_with_the_right_region_is_taken(aws_config):
    from deploy.aws import calls

    for profile in ("good", "blank"):
        client = calls.connect("deployer", profile)("cfn")
        assert client.meta.region_name == "us-east-1"
        assert client.meta.endpoint_url == "https://cloudformation.us-east-1.amazonaws.com"


@pytest.mark.parametrize(("profile", "variables", "said"), [
    ("far", {}, "eu-west-1"),
    ("good", {"AWS_REGION": "eu-west-1"}, "AWS_REGION"),
    ("good", {"AWS_DEFAULT_REGION": "eu-west-1"}, "AWS_DEFAULT_REGION"),
    ("good", {"AWS_ENDPOINT_URL": "https://example.com"}, "AWS_ENDPOINT_URL"),
    ("good", {"AWS_ENDPOINT_URL_S3": "https://example.com"}, "AWS_ENDPOINT_URL_S3"),
    ("bent", {}, "address"),
    ("parts", {}, "address"),
    ("nobody", {}, "aws configure --profile"),
])
def test_another_region_or_address_stops_before_any_call(aws_config, monkeypatch, profile, variables, said):
    from deploy.aws import calls

    for name, value in variables.items():
        monkeypatch.setenv(name, value)
    with pytest.raises(calls.Stop, match=re.escape(said)):
        calls.connect("deployer", profile)


@pytest.mark.parametrize("address", ["https://sts.example.com", "https://sts.amazonaws.com.example.com", "https://xamazonaws.com"])
def test_a_client_that_would_talk_to_somebody_else_is_not_handed_out(aws_config, monkeypatch, address):
    """Whatever bends the address, also in a way that the tool does not look for: the client itself is asked."""
    from types import SimpleNamespace

    from deploy.aws import calls

    monkeypatch.setattr(boto3.Session, "client", lambda *_, **__: SimpleNamespace(meta=SimpleNamespace(endpoint_url=address)))
    with pytest.raises(calls.Stop, match="not Amazon's"):
        calls.connect("deployer", "good")


HALF_KEY = "[half]\naws_access_key_id = AKIAEXAMPLEEXAMPLE09\n"
BAD_SSO = "[profile half]\nsso_session = nowhere\nsso_account_id = 111122223333\nsso_role_name = x\n"


@pytest.mark.parametrize(("credentials", "config"), [
    (HALF_KEY, ""),                                                                 # Enter at the question for the secret key
    ("", BAD_SSO),                                                                  # an SSO profile without its session
    ("", "[profile half]\nrole_arn = arn:aws:iam::111122223333:role/x\nsource_profile = nobody\n"),
    ("", "[profile half\nregion = us-east-1\n"),                                    # no file of AWS
])
def test_a_profile_that_is_half_made_is_named_with_the_way_to_make_it(aws_config, tmp_path, monkeypatch, credentials, config):
    from deploy.aws import calls

    file = tmp_path / "credentials"
    file.write_text(credentials, encoding="utf-8")
    aws_config.write_text(config, encoding="utf-8")
    monkeypatch.setenv("AWS_SHARED_CREDENTIALS_FILE", str(file))
    with pytest.raises(calls.AwsError, match="no complete profile") as error:
        calls.connect("admin", "half")
    assert 'aws configure --profile "half"' in str(error.value) and "aws configure sso" in str(error.value)


@pytest.mark.parametrize(("who", "command", "identity", "said"), [
    ("deployer", ("stack", "host", "--plan"), {"account": "111122223333"}, "another AWS account"),
    ("deployer", ("stack", "host", "--plan"), {"arn": ADMIN_ARN}, "MedCodex-Local"),
    ("admin", ("stack", "mail", "--plan"), {"arn": DEPLOYER_ARN}, "administrator"),
    ("admin", ("smtp-credentials", "--apply"), {"account": "111122223333"}, "another AWS account"),
])
def test_the_wrong_account_or_user_stops_before_the_first_writing_call(world, who, command, identity, said):
    (world.root / "deploy/secrets").mkdir(parents=True)
    (world.root / "deploy/secrets/staging.sops.yaml").write_text("x: y\n", encoding="utf-8")
    (world.home / "solace-keys").mkdir()
    (world.home / "solace-keys/staging.agekey").write_text("synthetic\n", encoding="utf-8")
    world.cloud.signed_in(who, **identity)
    assert world.tool(*command) == 3
    assert said in world.text
    world.cloud.all_used()


@pytest.mark.parametrize(("code", "said"), [
    ("AccessDeniedException", "check-grant"), ("UnauthorizedOperation", "check-grant"), ("ExpiredToken", "expired"),
    ("InvalidClientTokenId", "access key"), ("Throttling", "minute"), ("SomethingNew", "SomethingNew"),
])
def test_an_error_of_aws_is_one_sentence_with_the_next_step(world, code, said):
    world.cloud.signed_in("deployer")
    world.cloud.on("deployer", "cfn").add_client_error("describe_stacks", code, "for someone@example.com on\na resource")
    assert world.tool("stack", "host", "--plan") == 3
    assert said in world.text and "Traceback" not in world.text and "someone@" not in world.text
    assert len([line for line in world.text.splitlines() if line.startswith("STOP")]) == 1


def test_an_unexpected_error_is_no_traceback_and_shows_no_detail(world, monkeypatch):
    from deploy.aws import stacks

    def broken(*_args, **_options):
        raise RuntimeError(f"holds {SENTINEL}")

    monkeypatch.setattr(stacks, "plan", broken)
    assert world.tool("stack", "host", "--plan") == 3
    assert "RuntimeError" in world.text and SENTINEL not in world.text


# --------------------------------------------------------------------------- dry by default

DRY = [("stack", "grant"), ("stack", "mail"), ("stack", "host"), ("stack", "watch"), ("replace-host",), ("smtp-credentials",),
       ("models", "--try", "us.anthropic.synthetic-model-v1:0")]


@pytest.mark.parametrize("command", DRY, ids=" ".join)
def test_without_a_flag_nothing_is_called_and_the_calls_are_shown(world, command):
    assert world.tool(*command) == 0            # no profile was announced: any AWS call would raise
    assert world.ran == []
    assert "nothing was called" in world.text.lower() and re.search(r"\w+:[A-Z]\w+", world.text)
    assert "--plan" in world.text or "--apply" in world.text
    assert not [mail for mail in MAILBOXES if mail in world.text]


@pytest.mark.parametrize(("name", "stack", "others"), [
    ("grant", "solace-grant", "solace-mail"), ("mail", "solace-mail", "solace-grant"), ("watch", "solace-staging-watch", "solace-staging/")])
def test_a_dry_run_names_its_own_stack_and_what_goes_into_it(world, name, stack, others):
    world.tool("stack", name)
    assert world.text.count(f"stack/{stack}/") == 3 and f"stack/{others}" not in world.text
    if name == "grant":
        assert "solace-staging-boundary" in world.text and "SolaceStagingHostForMedCodexLocal" in world.text


def test_a_folder_with_a_mail_address_in_its_name_is_shown_as_it_is(tmp_path):
    """The owner copies it: a masked folder does not exist."""
    world = World(tmp_path / "first.last@corp.example.com")
    assert world.tool("init") == 0
    assert f'notepad "{world.settings_file}"' in world.text
    world.app().say(f"{world.root}: first.last@corp.example.com")
    assert world.lines[-1] == f"{world.root}: f***@corp.example.com"
    world.root = world.home / "second.last@corp.example.com"                        # a repository inside of the home folder
    world.app().say(f"{world.home} and {world.root}")
    assert world.lines[-1] == f"{world.home} and {world.root}"


def test_the_plan_of_a_mailbox_shows_a_masked_address(world):
    world.tool("stack", "host")
    assert "h***@example.com" in world.text


def test_every_line_is_plain_ascii(world):
    app = world.app()
    app.say("caf\u00e9 \u2014 owner@example.com, Name <second.one@mail.example.com>")
    assert world.lines[-1].isascii() and "o***@example.com" in world.lines[-1] and "s***@mail.example.com" in world.lines[-1]


def test_both_flags_together_are_refused(world):
    assert world.tool("stack", "host", "--plan", "--execute", CHANGE_SET) == 2


# --------------------------------------------------------------------------- the grant


def _grant(world) -> dict:
    from deploy.aws import stacks

    return json.loads(stacks.grant_template(world.root, ZONE))


def test_the_grant_is_built_from_the_four_files(world):
    resources = _grant(world)["Resources"]
    assert all(r["Type"] == "AWS::IAM::ManagedPolicy" for r in resources.values()) and len(resources) == 4
    by_name = {r["Properties"]["ManagedPolicyName"]: r["Properties"] for r in resources.values()}
    files = {"solace-staging-boundary": "solace-staging-boundary.json",
             "SolaceStagingRolesForMedCodexLocal": "solace-staging-roles-policy.json",
             "SolaceStagingDeployerForMedCodexLocal": "solace-staging-deployer-policy.json",
             "SolaceStagingHostForMedCodexLocal": "solace-staging-deployer-host-policy.json"}
    assert set(by_name) == set(files)
    for name, file in files.items():
        assert by_name[name]["PolicyDocument"] == json.loads(aws_file(file).replace("HOSTEDZONEIDNOTSET", ZONE))
        # the boundary is never attached: it grants nothing, it is the most that a role may hold
        assert by_name[name].get("Users") == (None if name == "solace-staging-boundary" else ["MedCodex-Local"])
    assert f"hostedzone/{ZONE}" in json.dumps(resources) and "HOSTEDZONEIDNOTSET" not in json.dumps(resources)


def test_the_grant_without_a_zone_opens_no_zone(world):
    from deploy.aws import stacks

    assert "hostedzone/HOSTEDZONEIDNOTSET" in stacks.grant_template(world.root, "")


def test_cfn_lint_accepts_the_grant(world, tmp_path):
    from deploy.aws import stacks
    from scripts.ci.iac_lint import CFN_LINT

    target = tmp_path / "grant.json"
    target.write_text(stacks.grant_template(world.root, ZONE), encoding="utf-8")
    result = subprocess.run([sys.executable, "-c", CFN_LINT, "--format", "json", str(target)], capture_output=True, text=True)
    assert result.returncode == 0 and json.loads(result.stdout or "[]") == [], result.stdout + result.stderr
    assert target.stat().st_size <= 51200 and target.read_text(encoding="utf-8").isascii()


def test_a_policy_that_is_too_long_stops_before_aws(world):
    path = world.root / AWS / "solace-staging-roles-policy.json"
    document = json.loads(path.read_text(encoding="utf-8"))
    document["Statement"].append({"Effect": "Allow", "Action": ["iam:" + "x" * 6200], "Resource": "*"})
    path.write_text(json.dumps(document), encoding="utf-8")
    assert world.tool("stack", "grant") == 3
    assert "6144" in world.text and "roles-policy" in world.text


class Seen:
    """Matches everything and keeps it."""

    value = None

    def __eq__(self, other) -> bool:
        self.value = other
        return True

    __hash__ = None


def change(name, action="Modify", replacement="False", kind="AWS::Any::Thing", because=()):
    row = {"Action": action, "LogicalResourceId": name, "ResourceType": kind,
           "Details": [{"Target": {"Attribute": "Properties", "Name": n, "RequiresRecreation": r}} for n, r in because]}
    return {"Type": "Resource", "ResourceChange": row if action != "Modify" else {**row, "Replacement": replacement}}


def expect_no_stack(world, who, name, *, listed=False):
    if listed:
        world.cloud.on(who, "cfn").add_response("describe_stacks", {"Stacks": [
            {"StackName": name, "CreationTime": WHEN, "StackStatus": "REVIEW_IN_PROGRESS"}]}, {"StackName": name})
    else:
        world.cloud.on(who, "cfn").add_client_error("describe_stacks", "ValidationError", f"Stack with id {name} does not exist",
                                                    expected_params={"StackName": name})


def expect_change_set(world, who, stack, changes, *, kind="CREATE", parameters=ANY, pages=1, status="CREATE_COMPLETE",
                      execution="AVAILABLE", reason="", created=True):
    cfn = world.cloud.on(who, "cfn")
    body = Seen()
    if created:
        cfn.add_response("create_change_set", {"Id": "x", "StackId": "y"}, {
            "StackName": stack, "ChangeSetName": CHANGE_SET, "ChangeSetType": kind, "TemplateBody": body,
            "Parameters": parameters, "Capabilities": ANY, "Tags": [{"Key": "Project", "Value": "solace-staging"}]})
    size = max(1, -(-len(changes) // pages))
    parts = [changes[at:at + size] for at in range(0, max(1, len(changes)), size)]
    for number, part in enumerate(parts):
        answer = {"ChangeSetName": CHANGE_SET, "Status": status, "ExecutionStatus": execution, "StatusReason": reason, "Changes": part}
        asked = {"StackName": stack, "ChangeSetName": CHANGE_SET}
        if number:
            asked["NextToken"] = str(number)
        if number + 1 < len(parts):
            answer["NextToken"] = str(number + 1)
        cfn.add_response("describe_change_set", answer, asked)
    return body


def _role(name, *, boundary):
    role = {"Path": "/", "RoleName": name, "RoleId": "AROAEXAMPLEEXAMPLE", "Arn": f"arn:aws:iam::{ACCOUNT}:role/{name}",
            "CreateDate": WHEN}
    return {**role, "PermissionsBoundary": {"PermissionsBoundaryArn": BOUNDARY}} if boundary else role


def expect_grant_checks(world, *, roles=(), quota=5.0, zone="example.com.", private=False, policies=False):
    iam = world.cloud.on("admin", "iam")
    # list_roles never shows the boundary (IAM API reference), so each role is asked for
    iam.add_response("list_roles", {"Roles": [_role(r["RoleName"], boundary=False) for r in roles] + [_role("other-work", boundary=False)],
                                    "IsTruncated": False})
    for role in roles:
        iam.add_response("get_role", {"Role": role}, {"RoleName": role["RoleName"]})
        if "PermissionsBoundary" not in role:
            return
    world.cloud.on("admin", "zones").add_response("get_hosted_zone", {"HostedZone": {
        "Id": f"/hostedzone/{ZONE}", "Name": zone, "CallerReference": "x", "Config": {"PrivateZone": private}}}, {"Id": ZONE})
    if zone != "example.com." or private:
        return
    world.cloud.on("admin", "quotas").add_response("get_service_quota", {"Quota": {"Value": quota}},
                                                   {"ServiceCode": "ec2", "QuotaCode": "L-1216C47A"})
    if policies is not None:
        name = "solace-staging-boundary"
        if policies:
            iam.add_response("get_policy", {"Policy": {"PolicyName": name, "Arn": BOUNDARY}}, {"PolicyArn": BOUNDARY})
        else:
            for _ in range(4):
                iam.add_client_error("get_policy", "NoSuchEntity", "none")


def test_the_grant_is_planned_after_the_look_for_older_roles(world):
    world.cloud.signed_in("admin")
    expect_no_stack(world, "admin", "solace-grant")
    expect_grant_checks(world, roles=[_role("solace-staging-role", boundary=True)])
    body = expect_change_set(world, "admin", "solace-grant", [change("Boundary", "Add", kind="AWS::IAM::ManagedPolicy")])
    assert world.tool("stack", "grant", "--plan") == 0
    world.cloud.all_used()
    assert world.cloud.profiles == [("admin", "owner admin")]
    assert json.loads(body.value) == _grant(world)
    assert f"stack grant --execute {CHANGE_SET}" in world.text and "admin profile" in world.text
    assert re.search(r"vCPU.*5", world.text) and "Boundary" in world.text


def test_an_older_role_without_the_boundary_stops_the_grant(world):
    world.cloud.signed_in("admin")
    expect_no_stack(world, "admin", "solace-grant")
    expect_grant_checks(world, roles=[_role("solace-staging-old", boundary=False)])
    assert world.tool("stack", "grant", "--plan") == 3
    assert "solace-staging-old" in world.text
    world.cloud.all_used()


def test_a_role_that_is_held_by_another_boundary_stops_the_grant(world):
    wider = {**_role("solace-staging-old", boundary=True),
             "PermissionsBoundary": {"PermissionsBoundaryArn": "arn:aws:iam::aws:policy/AdministratorAccess"}}
    world.cloud.signed_in("admin")
    expect_no_stack(world, "admin", "solace-grant")
    iam = world.cloud.on("admin", "iam")
    iam.add_response("list_roles", {"Roles": [_role("solace-staging-old", boundary=False)], "IsTruncated": False})
    iam.add_response("get_role", {"Role": wider}, {"RoleName": "solace-staging-old"})
    assert world.tool("stack", "grant", "--plan") == 3
    assert "older roles" in world.text and "solace-staging-old" in world.text
    world.cloud.all_used()


def test_a_role_that_came_after_the_plan_stops_the_run_of_the_grant(world):
    changes = [change("Boundary", "Add")]
    world.cloud.signed_in("admin")
    expect_no_stack(world, "admin", "solace-grant")
    expect_grant_checks(world)
    expect_change_set(world, "admin", "solace-grant", changes)
    assert world.tool("stack", "grant", "--plan") == 0
    world.cloud.signed_in("admin")
    expect_no_stack(world, "admin", "solace-grant", listed=True)
    expect_grant_checks(world, roles=[_role("solace-staging-old", boundary=False)])
    assert world.tool("stack", "grant", "--execute", CHANGE_SET) == 3
    assert "older roles" in world.text and "solace-staging-old" in world.text
    world.cloud.all_used()                                                          # the change set was not even read


@pytest.mark.parametrize("zone", [{"zone": "other.example."}, {"private": True}])
def test_a_zone_that_is_not_the_domains_public_one_stops_the_grant(world, zone):
    world.cloud.signed_in("admin")
    expect_no_stack(world, "admin", "solace-grant")
    expect_grant_checks(world, **zone)
    assert world.tool("stack", "grant", "--plan") == 3
    assert "hosted_zone_id" in world.text
    world.cloud.all_used()


def test_policies_that_were_made_by_hand_stop_the_grant_with_the_way_out(world):
    world.cloud.signed_in("admin")
    expect_no_stack(world, "admin", "solace-grant")
    expect_grant_checks(world, policies=True)
    assert world.tool("stack", "grant", "--plan") == 3
    assert "solace-staging-boundary" in world.text and "by hand" in world.text
    world.cloud.all_used()


def test_policies_that_cannot_be_looked_for_stop_the_grant(world):
    """Only "there is none" is an answer that lets it go on."""
    world.cloud.signed_in("admin")
    expect_no_stack(world, "admin", "solace-grant")
    expect_grant_checks(world, policies=None)
    world.cloud.on("admin", "iam").add_client_error("get_policy", "AccessDenied", "no")
    assert world.tool("stack", "grant", "--plan") == 3
    assert "iam:GetPolicy" in world.text
    world.cloud.all_used()


def test_a_quota_that_is_too_small_is_said(world):
    world.cloud.signed_in("admin")
    expect_no_stack(world, "admin", "solace-grant")
    expect_grant_checks(world, quota=1.0)
    expect_change_set(world, "admin", "solace-grant", [change("Boundary", "Add")])
    assert world.tool("stack", "grant", "--plan") == 0
    assert "too small" in world.text and "Service Quotas" in world.text


# --------------------------------------------------------------------------- plan, then exactly that plan


OUTPUTS = {"InstanceId": INSTANCE, "ArtifactBucketName": BUCKET, "PublicIp": "192.0.2.10", "BackupBucketName": BACKUPS,
           "BackupKmsKeyArn": KMS, "AlarmTopicArn": TOPIC}


def host_stack(status="CREATE_COMPLETE", *, updated=None, environment="staging", outputs=OUTPUTS, **parameters):
    values = {"EnvironmentName": environment, "SubnetId": SETTINGS["subnet_id"], "DataVolumeSizeGb": "250",
              "OnCallEmail": "host.alarms@example.com", "PinnedAmiId": "",
              "LatestAmiId": "/aws/service/x", **parameters}
    stack = {"StackName": "solace-staging", "CreationTime": WHEN, "StackStatus": status,
             "Parameters": [{"ParameterKey": k, "ParameterValue": v} for k, v in values.items()],
             "Outputs": [{"OutputKey": k, "OutputValue": v} for k, v in outputs.items()]}
    return {**stack, "LastUpdatedTime": updated} if updated else stack


def expect_host(world, *args, **options):
    world.cloud.on("deployer", "cfn").add_response("describe_stacks", {"Stacks": [host_stack(*args, **options)]},
                                                   {"StackName": "solace-staging"})


def expect_instance(world, state="running", image=IMAGE):
    world.cloud.on("deployer", "ec2").add_response("describe_instances", {"Reservations": [{"Instances": [
        {"InstanceId": INSTANCE, "ImageId": image, "State": {"Name": state}}]}]}, {"InstanceIds": [INSTANCE]})


def _given(parameters) -> dict:
    return {p["ParameterKey"]: p.get("ParameterValue", "KEPT" if p.get("UsePreviousValue") else None) for p in parameters}


def test_a_new_host_gets_the_settings_and_the_newest_image(world):
    world.cloud.signed_in("deployer")
    expect_no_stack(world, "deployer", "solace-staging")
    seen = Seen()
    body = expect_change_set(world, "deployer", "solace-staging", [change("Instance", "Add"), change("DataVolume", "Add")],
                             parameters=seen)
    assert world.tool("stack", "host", "--plan") == 0
    world.cloud.all_used()
    assert _given(seen.value) == {
        "EnvironmentName": "staging", "InstanceType": "m5.xlarge", "SubnetId": SETTINGS["subnet_id"],
        "OnCallEmail": "host.alarms@example.com", "DomainName": "app.example.com", "HostedZoneId": ZONE,
        "BedrockInvokeResourceArns": ",".join(SETTINGS["bedrock_model_arns"])}
    assert body.value == aws_file("solace-staging.yaml")
    assert "host.alarms@example.com" not in world.text and "h***@example.com" in world.text
    assert "Dry run" not in world.text and "nothing was changed yet" in world.text.lower()


def test_an_update_pins_the_running_image_and_keeps_what_the_settings_do_not_name(world):
    world.cloud.signed_in("deployer")
    expect_host(world)
    expect_instance(world)
    seen = Seen()
    expect_change_set(world, "deployer", "solace-staging", [change("AlarmTopic")], kind="UPDATE", parameters=seen)
    assert world.tool("stack", "host", "--plan") == 0
    given = _given(seen.value)
    assert given["PinnedAmiId"] == IMAGE
    assert given["DataVolumeSizeGb"] == "KEPT" and given["LatestAmiId"] == "KEPT"   # a value left out falls back to the default


def test_an_update_without_a_readable_host_stops(world):
    world.cloud.signed_in("deployer")
    expect_host(world)
    world.cloud.on("deployer", "ec2").add_response("describe_instances", {"Reservations": []})
    assert world.tool("stack", "host", "--plan") == 3
    assert "image" in world.text
    world.cloud.all_used()


@pytest.mark.parametrize("command", [("stack", "host", "--plan"), ("replace-host", "--plan")])
def test_a_changed_environment_is_refused(world, command):
    world.settings(environment="production")
    world.cloud.signed_in("deployer")
    expect_host(world)
    assert world.tool(*command) == 3
    assert "new stack" in world.text and "production" in world.text
    # the harmless way comes first, and it says what to write
    first = "Correct the line environment in your settings file to staging"
    assert first in world.text and world.text.index(first) < world.text.index("section 8") and "deletes" in world.text
    world.cloud.all_used()


@pytest.mark.parametrize("command", [("session",), ("status",), ("preflight", "--for", "gate"), ("ship", "--rev", "REV", "--apply")], ids=" ".join)
def test_a_command_that_makes_no_stack_never_advises_to_delete_one(ship_world, command):
    world = ship_world
    world.settings(environment="production")
    (world.root / "deploy/secrets/production.sops.yaml").write_text(ENCRYPTED, encoding="utf-8")
    world.cloud.signed_in("deployer")
    expect_host(world)
    assert world.tool(*[REV if part == "REV" else part for part in command]) in (1, 3)
    assert "Correct the line environment in your settings file to staging" in world.text
    assert not re.search(r"section 8|tear|delete|new stack", world.text, re.I)


def test_a_host_that_does_not_say_its_environment_stops_without_a_guess(world):
    world.cloud.signed_in("deployer")
    expect_host(world, environment="")
    assert world.tool("stack", "host", "--plan") == 3
    assert "does not say" in world.text and "Correct the line" not in world.text and "section 8" not in world.text


def test_a_stack_of_another_environment_stops_the_run_of_a_plan(world):
    changes = [change("Instance", "Add")]
    _planned(world, changes, name="host")
    expect_host(world, environment="production")                                    # somebody else made it meanwhile
    assert world.tool("stack", "host", "--execute", CHANGE_SET) == 3
    assert "production" in world.text and "settings say staging" in world.text
    world.cloud.all_used()


def test_a_parameter_that_the_tool_does_not_know_stops(world):
    path = world.root / AWS / "solace-staging.yaml"
    path.write_text(path.read_text(encoding="utf-8").replace("\nParameters:\n", "\nParameters:\n  NewThing:\n    Type: String\n", 1),
                    encoding="utf-8")
    world.cloud.signed_in("deployer")
    expect_no_stack(world, "deployer", "solace-staging")
    assert world.tool("stack", "host", "--plan") == 3
    assert "NewThing" in world.text
    world.cloud.all_used()


def test_a_setting_that_the_template_does_not_take_stops_before_aws(world):
    path = world.root / AWS / "solace-mail.yaml"
    path.write_text("Parameters:\n  DomainName: {Type: String}\n  HostedZoneId: {Type: String}\nResources: {}\n", encoding="utf-8")
    assert world.tool("stack", "mail") == 3
    assert "does not take SenderAddress" in world.text


def test_a_template_that_is_too_long_stops_before_aws(world):
    with (world.root / AWS / "solace-mail.yaml").open("a", encoding="utf-8") as handle:
        handle.write("# " + "x" * 51200 + "\n")
    assert world.tool("stack", "mail") == 3
    assert "51200" in world.text


@pytest.mark.parametrize("name", ["host", "mail", "watch"])
def test_the_tool_fills_every_parameter_of_each_template(world, name):
    """A new parameter without a default is a red test, not a stop."""
    from deploy.aws import stacks

    stack = stacks.STACKS[name]
    declared = stacks.template_parameters((world.root / AWS / stack.template).read_text(encoding="utf-8"))
    offered = stacks.values(world.app(), stack)
    assert [p for p, has_default in declared.items() if not has_default and p not in offered] == []
    assert set(offered) <= set(declared), "a setting of the owner that the template does not take would be lost"


def _stack_answer(status, name="solace-staging"):
    return {"Stacks": [{"StackName": name, "CreationTime": WHEN, "StackStatus": status}]}


@pytest.mark.parametrize(("status", "said"), [
    ("ROLLBACK_COMPLETE", "aws cloudformation delete-stack"), ("UPDATE_IN_PROGRESS", "still"),
    ("UPDATE_ROLLBACK_FAILED", "UPDATE_ROLLBACK_FAILED"), ("DELETE_FAILED", "DELETE_FAILED"),
])
def test_a_stack_in_another_state_is_explained_and_left_alone(world, status, said):
    world.cloud.signed_in("deployer")
    world.cloud.on("deployer", "cfn").add_response("describe_stacks", _stack_answer(status))
    if status == "ROLLBACK_COMPLETE":
        _expect_events(world, "deployer", "solace-staging", [("DnsApex", "CREATE_FAILED", "no right for owner@example.com"),
                                                            ("Other", "CREATE_FAILED", "Resource creation cancelled")])
    assert world.tool("stack", "host", "--plan") == 3
    assert said in world.text
    if status == "ROLLBACK_COMPLETE":
        assert "undone" in world.text and "DnsApex" in world.text and "Other" not in world.text and "owner@" not in world.text
    world.cloud.all_used()


def _expect_events(world, who, stack, failures, start="CREATE_IN_PROGRESS"):
    def event(name, status, reason="", kind="AWS::X::Y"):
        return {"StackId": "s", "EventId": name + status, "StackName": stack, "Timestamp": WHEN, "LogicalResourceId": name,
                "PhysicalResourceId": "s" if name == stack else "p", "ResourceType": kind, "ResourceStatus": status,
                "ResourceStatusReason": reason}
    newest_first = [event(*failure) for failure in reversed(failures)]
    world.cloud.on(who, "cfn").add_response("describe_stack_events", {"StackEvents": [
        *newest_first, event(stack, start, kind="AWS::CloudFormation::Stack"), event("Ancient", "UPDATE_FAILED", "years ago")]},
        {"StackName": stack})


GUARDED = ("Instance", "DataVolume", "BackupBucket", "BackupKmsKey")
RESIZE = [("InstanceType", "Conditionally"), ("UserData", "Conditionally"), ("Tags", "Never")]
ZONE_ONLY = [("AvailabilityZone", "Always")]


@pytest.mark.parametrize(("command", "changes", "stops"), [
    *[("stack host", [change("AlarmTopic"), change(name, "Remove")], True) for name in GUARDED],
    *[("stack host", [change(name, replacement="True", because=[("X", "Always")])], True) for name in GUARDED],
    *[("stack host", [change(name, "Dynamic")], True) for name in GUARDED],
    *[("stack host", [change(name, "Add")], True) for name in GUARDED],        # it is there: a plan that makes it lost it
    *[("stack host", [change(name, replacement="Conditional", because=[("X", "Conditionally")])], True) for name in GUARDED],
    ("stack host", [change("Instance", replacement="Conditional")], True),       # no reason given: unknown
    ("stack host", [change("Instance", replacement="Conditional", because=RESIZE)], False),
    ("stack host", [change("DataVolume", because=[("Size", "Never")]), change("DnsApi", "Remove")], False),
    ("replace-host", [change("Instance", replacement="True", because=[("ImageId", "Always")])], False),
    ("replace-host", [change("Instance", replacement="True"), change("DataVolume", replacement="Conditional", because=ZONE_ONLY)], False),
    ("replace-host", [change("Instance", replacement="True"), change("DataVolume", replacement="True", because=ZONE_ONLY)], True),
    ("replace-host", [change("Instance", replacement="True"), change("DataVolume", replacement="Conditional",
                                                                     because=[("Encrypted", "Always")])], True),
    ("replace-host", [change("Instance", "Remove")], True),
    ("replace-host", [change("Instance", replacement="True"), change("BackupBucket", replacement="Conditional", because=ZONE_ONLY)], True),
    ("replace-host", [change("AlarmTopic")], True),                              # the host stays: this is no new host
])
def test_what_holds_the_data_is_never_removed_or_replaced(world, command, changes, stops):
    world.cloud.signed_in("deployer")
    expect_host(world)
    if command == "stack host":
        expect_instance(world)
    expect_change_set(world, "deployer", "solace-staging", changes, kind="UPDATE")
    code = world.tool(*command.split(), "--plan")
    world.cloud.all_used()
    assert code == (3 if stops else 0)
    assert ("--execute" in world.text) != stops                                   # no way on is offered
    if stops:
        assert "STOP" in world.text
        removed = [row["ResourceChange"]["LogicalResourceId"] for row in changes if row["ResourceChange"]["Action"] == "Remove"]
        assert all(f"{name} would or could be removed" in world.text for name in removed)
        assert world.tool(*command.split(), "--execute", CHANGE_SET) == 3         # and the plan was not kept
        assert "--plan" in world.text


def test_a_long_plan_is_read_to_its_end(world):
    world.cloud.signed_in("deployer")
    expect_host(world)
    expect_instance(world)
    expect_change_set(world, "deployer", "solace-staging", [change("AlarmTopic"), change("BackupBucket", "Remove")], kind="UPDATE", pages=2)
    assert world.tool("stack", "host", "--plan") == 3
    assert "BackupBucket" in world.text
    world.cloud.all_used()


def test_a_plan_without_changes_says_so(world):
    world.cloud.signed_in("deployer")
    expect_host(world)
    expect_instance(world)
    expect_change_set(world, "deployer", "solace-staging", [], kind="UPDATE", status="FAILED", execution="UNAVAILABLE",
                      reason="The submitted information didn't contain changes. Submit different information to create a change set.")
    assert world.tool("stack", "host", "--plan") == 0
    assert "nothing to change" in world.text.lower() and "--execute" not in world.text


def test_a_plan_that_aws_refuses_is_explained(world):
    world.cloud.signed_in("deployer")
    expect_no_stack(world, "deployer", "solace-staging")
    expect_change_set(world, "deployer", "solace-staging", [], status="FAILED", execution="UNAVAILABLE",
                      reason="Parameter OnCallEmail someone@example.com is wrong")
    assert world.tool("stack", "host", "--plan") == 3
    assert "Parameter OnCallEmail" in world.text and "someone@" not in world.text


def _planned(world, changes, *, name="mail"):
    stack, who = {"mail": ("solace-mail", "admin"), "host": ("solace-staging", "deployer")}[name]
    world.cloud.signed_in(who)
    expect_no_stack(world, who, stack)
    expect_change_set(world, who, stack, changes)
    assert world.tool("stack", name, "--plan") == 0
    world.cloud.all_used()
    world.cloud.signed_in(who)
    return stack, who


def test_execute_runs_the_plan_that_was_shown_and_waits_for_the_end(world):
    changes = [change("MailIdentity", "Add"), change("MailSender", "Add")]
    stack, who = _planned(world, changes)
    expect_no_stack(world, who, stack, listed=True)
    expect_change_set(world, who, stack, changes, created=False)
    cfn = world.cloud.on(who, "cfn")
    cfn.add_response("execute_change_set", {}, {"StackName": stack, "ChangeSetName": CHANGE_SET})
    cfn.add_response("describe_stacks", _stack_answer("CREATE_IN_PROGRESS", stack))
    cfn.add_client_error("describe_stacks", "Throttling", "slow down")             # a poll may fail
    finished = _stack_answer("CREATE_COMPLETE", stack)
    finished["Stacks"][0]["Outputs"] = [{"OutputKey": "DkimRecord1", "OutputValue": "one._domainkey"}]
    cfn.add_response("describe_stacks", finished)
    assert world.tool("stack", "mail", "--execute", CHANGE_SET) == 0
    world.cloud.all_used()
    assert "DkimRecord1" in world.text and "production access" in world.text and world.naps
    world.cloud.signed_in(who)
    assert world.tool("stack", "mail", "--execute", CHANGE_SET) == 3               # once


def test_a_new_plan_that_fails_takes_the_earlier_one_away(world):
    stack, who = _planned(world, [change("MailIdentity", "Add")])
    expect_no_stack(world, who, stack, listed=True)
    expect_change_set(world, who, stack, [], status="FAILED", execution="UNAVAILABLE", reason="Template error")
    assert world.tool("stack", "mail", "--plan") == 3
    assert world.tool("stack", "mail", "--execute", CHANGE_SET) == 3
    assert "only the last plan" in world.text
    world.cloud.all_used()


@pytest.mark.parametrize("name", ["owner-20261227115959", "--help-me", "owner-20261227120000;id"])
def test_execute_takes_no_other_plan(world, name):
    _planned(world, [change("MailIdentity", "Add")])
    assert world.tool("stack", "mail", f"--execute={name}") in (2, 3)
    assert world.cloud.profiles == [("admin", "owner admin")]                      # the plan's own call, and no other


def test_a_plan_of_one_command_does_not_run_under_another(world):
    world.cloud.signed_in("deployer")
    expect_host(world)
    expect_change_set(world, "deployer", "solace-staging", [change("Instance", replacement="True")], kind="UPDATE")
    assert world.tool("replace-host", "--plan") == 0
    assert world.tool("stack", "host", "--execute", CHANGE_SET) == 3
    world.cloud.all_used()


@pytest.mark.parametrize(("changes", "options"), [
    ([change("MailIdentity", "Add"), change("Another", "Add")], {}),               # not what was shown
    ([change("MailIdentity", "Add")], {"execution": "OBSOLETE"}),
    ([change("MailIdentity", "Add")], {"status": "DELETE_COMPLETE"}),
])
def test_a_plan_that_changed_or_is_old_does_not_run(world, changes, options):
    stack, who = _planned(world, [change("MailIdentity", "Add")])
    expect_no_stack(world, who, stack, listed=True)
    expect_change_set(world, who, stack, changes, created=False, **options)
    assert world.tool("stack", "mail", "--execute", CHANGE_SET) == 3
    assert "--plan" in world.text
    world.cloud.all_used()


def test_a_failed_run_names_the_first_cause(world):
    changes = [change("Instance", "Add")]
    stack, who = _planned(world, changes, name="host")
    expect_no_stack(world, who, stack, listed=True)
    expect_change_set(world, who, stack, changes, created=False)
    cfn = world.cloud.on(who, "cfn")
    cfn.add_response("execute_change_set", {})
    cfn.add_response("describe_stacks", _stack_answer("ROLLBACK_COMPLETE"))
    _expect_events(world, who, stack, [("BackupKmsKey", "CREATE_FAILED", "kms:EnableKeyRotation refused for owner@example.com"),
                                       ("Instance", "CREATE_FAILED", "Resource creation cancelled")])
    assert world.tool("stack", "host", "--execute", CHANGE_SET) == 1
    world.cloud.all_used()
    assert "BackupKmsKey" in world.text and "EnableKeyRotation" in world.text and "owner@" not in world.text
    assert "years ago" not in world.text and "delete-stack" in world.text


def test_the_state_of_before_is_not_read_as_the_end_of_an_update(world):
    earlier, later = WHEN, datetime(2026, 12, 27, 12, 5, tzinfo=timezone.utc)
    changes = [change("AlarmTopic")]
    world.cloud.signed_in("deployer")
    expect_host(world, "UPDATE_COMPLETE", updated=earlier)
    expect_instance(world)
    expect_change_set(world, "deployer", "solace-staging", changes, kind="UPDATE")
    assert world.tool("stack", "host", "--plan") == 0
    world.cloud.signed_in("deployer")
    expect_host(world, "UPDATE_COMPLETE", updated=earlier)
    expect_change_set(world, "deployer", "solace-staging", changes, created=False)
    world.cloud.on("deployer", "cfn").add_response("execute_change_set", {})
    expect_host(world, "UPDATE_COMPLETE", updated=earlier)                         # CloudFormation has not begun yet
    expect_host(world, "UPDATE_ROLLBACK_COMPLETE", updated=later)
    _expect_events(world, "deployer", "solace-staging", [("AlarmTopic", "UPDATE_FAILED", "no")], start="UPDATE_IN_PROGRESS")
    assert world.tool("stack", "host", "--execute", CHANGE_SET) == 1
    world.cloud.all_used()


def test_a_run_that_was_seen_at_work_ends_even_when_the_state_is_the_one_of_before(world):
    changes = [change("AlarmTopic")]
    world.cloud.signed_in("deployer")
    expect_host(world, "UPDATE_COMPLETE", updated=WHEN)
    expect_instance(world)
    expect_change_set(world, "deployer", "solace-staging", changes, kind="UPDATE")
    assert world.tool("stack", "host", "--plan") == 0
    world.cloud.signed_in("deployer")
    expect_host(world, "UPDATE_COMPLETE", updated=WHEN)
    expect_change_set(world, "deployer", "solace-staging", changes, created=False)
    world.cloud.on("deployer", "cfn").add_response("execute_change_set", {})
    expect_host(world, "UPDATE_IN_PROGRESS", updated=WHEN)
    expect_host(world, "UPDATE_COMPLETE", updated=WHEN)
    assert world.tool("stack", "host", "--execute", CHANGE_SET) == 0
    world.cloud.all_used()


def test_the_watch_is_made_by_the_owner_and_names_the_host_that_it_watches(world):
    """A budget needs rights that the grant leaves out, and the topic is its own: the one of the host goes with the host."""
    world.cloud.signed_in("admin")
    expect_no_stack(world, "admin", WATCH)
    seen = Seen()
    body = expect_change_set(world, "admin", WATCH, [change("AlertPathAlarm", "Add")], parameters=seen)
    assert world.tool("stack", "watch", "--plan") == 0
    world.cloud.all_used()
    assert world.cloud.profiles == [("admin", "owner admin")]
    assert _given(seen.value) == {"OnCallEmail": "host.alarms@example.com", "HostStackName": "solace-staging", "MonthlyBudgetUsd": "200"}
    assert body.value == aws_file("solace-staging-watch.yaml")


def _run_the_watch(world):
    changes = [change("AlertPathAlarm", "Add")]
    world.cloud.signed_in("admin")
    expect_no_stack(world, "admin", WATCH)
    expect_change_set(world, "admin", WATCH, changes)
    assert world.tool("stack", "watch", "--plan") == 0
    world.cloud.signed_in("admin")
    expect_no_stack(world, "admin", WATCH, listed=True)
    expect_change_set(world, "admin", WATCH, changes, created=False)
    cfn = world.cloud.on("admin", "cfn")
    cfn.add_response("execute_change_set", {}, {"StackName": WATCH, "ChangeSetName": CHANGE_SET})
    cfn.add_response("describe_stacks", _stack_answer("CREATE_COMPLETE", WATCH))
    assert world.tool("stack", "watch", "--execute", CHANGE_SET) == 0
    world.cloud.all_used()


def test_after_the_watch_comes_its_mail_and_then_the_gate(world):
    """It is made before the first start: nothing runs yet that the owner could stop to try it."""
    _run_the_watch(world)
    after = world.text.split("Done:", 1)[1]
    assert "Confirm subscription" in after and "second mail" in after and "Alertmanager" not in after
    assert "first start" in after and after.index("Confirm subscription") < after.index("preflight --for gate")


def test_another_mailbox_for_the_watch_is_no_update(world):
    """AWS cannot change the mails of a budget: the update would fail in the middle."""
    live = _stack_answer("CREATE_COMPLETE", WATCH)
    live["Stacks"][0]["Parameters"] = [{"ParameterKey": "OnCallEmail", "ParameterValue": "before@example.com"}]
    world.cloud.signed_in("admin")
    world.cloud.on("admin", "cfn").add_response("describe_stacks", live, {"StackName": WATCH})
    assert world.tool("stack", "watch", "--plan") == 3
    world.cloud.all_used()                                                          # no plan was made
    assert f"cloudformation delete-stack --stack-name {WATCH}" in world.text and "--plan" in world.text and "before@" not in world.text


# --------------------------------------------------------------------------- a new host on purpose


def _explains_the_stop(text):
    """A planned stop as in DEPLOY.md 2.1, 3.1 and 8: the backup, the mails of the watcher, the services in order, the rest, the host."""
    order = [text.index(part) for part in ("backup status", "cloudwatch disable-alarm-actions", "stop the services in order", "docker compose stop",
                                           "ec2 stop-instances")]
    assert order == sorted(order) and "3.1" in text
    for name in ("alert-path", "mail-relay", "edge"):
        assert f"{WATCH}-{name}" in text


def _replacement(world, state):
    changes = [change("Instance", replacement="True"), change("DataVolume", replacement="Conditional", because=ZONE_ONLY)]
    world.cloud.signed_in("deployer")
    expect_host(world, PinnedAmiId=IMAGE)
    seen = Seen()
    expect_change_set(world, "deployer", "solace-staging", changes, kind="UPDATE", parameters=seen)
    assert world.tool("replace-host", "--plan") == 0
    given = _given(seen.value)
    # another zone would replace the volume by an empty one: only the image changes
    assert given.pop("PinnedAmiId") == "" and set(given.values()) == {"KEPT"}
    assert "newest Amazon image" in world.text
    _explains_the_stop(world.text)
    world.cloud.signed_in("deployer")
    expect_host(world, PinnedAmiId=IMAGE)
    expect_change_set(world, "deployer", "solace-staging", changes, created=False)
    expect_instance(world, state)


def test_a_host_that_runs_is_not_replaced(world):
    _replacement(world, "running")
    assert world.tool("replace-host", "--execute", CHANGE_SET) == 3
    _explains_the_stop(world.text)
    world.cloud.all_used()


def test_an_update_that_stops_the_host_explains_the_stop_and_the_way_back(world):
    changes = [change("Instance", replacement="Conditional", because=RESIZE)]
    world.cloud.signed_in("deployer")
    expect_host(world)
    expect_instance(world)
    expect_change_set(world, "deployer", "solace-staging", changes, kind="UPDATE")
    assert world.tool("stack", "host", "--plan") == 0
    text = world.text
    order = [text.index(part) for part in ("cloudwatch disable-alarm-actions", "stop the services in order", "--execute")]
    assert order == sorted(order) and "ec2 stop-instances" not in text              # AWS stops it by itself
    world.cloud.signed_in("deployer")
    expect_host(world)
    expect_change_set(world, "deployer", "solace-staging", changes, created=False)
    world.cloud.on("deployer", "cfn").add_response("execute_change_set", {})
    expect_host(world, "UPDATE_COMPLETE", updated=WHEN)
    assert world.tool("stack", "host", "--execute", CHANGE_SET) == 0
    after = world.text.split("Done:", 1)[1]
    steps = [after.index(part) for part in ("aws session", "unlock", "first-start", "enable-alarm-actions")]
    assert steps == sorted(steps) and "Confirm subscription" not in after           # that was the first time
    world.cloud.all_used()


def _volume(state, attached=None):
    return {"Volumes": [{"VolumeId": VOLUME, "State": state, "Attachments": [{"InstanceId": attached, "State": "attached"}] if attached else []}]}


def test_the_data_volume_is_free_before_the_new_host_is_made(world):
    _replacement(world, "stopped")
    cfn, ec2 = world.cloud.on("deployer", "cfn"), world.cloud.on("deployer", "ec2")
    cfn.add_response("describe_stack_resource", {"StackResourceDetail": {
        "LogicalResourceId": "DataVolume", "PhysicalResourceId": VOLUME, "ResourceType": "AWS::EC2::Volume",
        "LastUpdatedTimestamp": WHEN, "ResourceStatus": "CREATE_COMPLETE"}},
        {"StackName": "solace-staging", "LogicalResourceId": "DataVolume"})
    ec2.add_response("describe_volumes", _volume("in-use", INSTANCE), {"VolumeIds": [VOLUME]})
    ec2.add_response("detach_volume", {"State": "detaching"}, {"VolumeId": VOLUME, "InstanceId": INSTANCE})
    ec2.add_response("describe_volumes", _volume("in-use", INSTANCE), {"VolumeIds": [VOLUME]})
    ec2.add_response("describe_volumes", _volume("available"), {"VolumeIds": [VOLUME]})
    cfn.add_response("execute_change_set", {}, {"StackName": "solace-staging", "ChangeSetName": CHANGE_SET})
    expect_host(world, "UPDATE_COMPLETE", updated=WHEN)
    order = []
    for client in (cfn.client, ec2.client):
        client.meta.events.register("before-parameter-build", lambda model, **_: order.append(model.name))
    assert world.tool("replace-host", "--execute", CHANGE_SET) == 0
    world.cloud.all_used()
    assert order[-3:-1] == ["DescribeVolumes", "ExecuteChangeSet"]
    # the new host has no code, no settings and no secrets: only the data moves (DEPLOY.md 2.1)
    after = world.text.split("Done:", 1)[1]
    steps = [after.index(part) for part in ("aws status", "aws ship --rev COMMIT --apply", "aws session", "unlock", "first-start", "enable-alarm-actions")]
    assert steps == sorted(steps)


def _expect_volume(world, *states):
    world.cloud.on("deployer", "cfn").add_response("describe_stack_resource", {"StackResourceDetail": {
        "LogicalResourceId": "DataVolume", "PhysicalResourceId": VOLUME, "ResourceType": "AWS::EC2::Volume",
        "LastUpdatedTimestamp": WHEN, "ResourceStatus": "CREATE_COMPLETE"}})
    for state in states:
        world.cloud.on("deployer", "ec2").add_response("describe_volumes", state)


def _expect_state(world, execution, status="CREATE_COMPLETE", *, updated=None):
    """What is read after the start of a run has failed: the stack, and what AWS did with the plan."""
    expect_host(world, status, updated=updated, PinnedAmiId=IMAGE)
    world.cloud.on("deployer", "cfn").add_response("describe_change_set", {
        "ChangeSetName": CHANGE_SET, "Status": "CREATE_COMPLETE", "ExecutionStatus": execution, "Changes": []},
        {"StackName": "solace-staging", "ChangeSetName": CHANGE_SET})


TIMEOUT = ReadTimeoutError(endpoint_url="https://cloudformation.us-east-1.amazonaws.com")
ATTACH, START = "ec2 attach-volume", "ec2 start-instances"


@pytest.mark.parametrize("error", [TIMEOUT, KeyboardInterrupt()], ids=["timeout", "ctrl-c"])
@pytest.mark.parametrize("state", [("AVAILABLE", "UPDATE_IN_PROGRESS"), ("OBSOLETE", "UPDATE_COMPLETE"), ("EXECUTE_FAILED", "CREATE_COMPLETE"),
                                   None], ids=str)
def test_a_start_with_an_unknown_end_never_says_to_attach_the_volume(world, error, state):
    """AWS may have begun: two hosts would then want the one volume."""
    _replacement(world, "stopped")
    _expect_volume(world, _volume("available"))
    cfn = world.cloud.on("deployer", "cfn")
    world.cloud.lost("deployer", "cfn", "execute_change_set", error)
    if isinstance(error, TIMEOUT.__class__):
        if state:
            _expect_state(world, *state, updated=None if state[1] == "CREATE_COMPLETE" else WHEN)     # as before the run, or not
        else:
            cfn.add_client_error("describe_stacks", "Throttling", "slow down")
    assert world.tool("replace-host", "--execute", CHANGE_SET) == 3
    world.cloud.all_used()
    assert ATTACH not in world.text and START not in world.text
    assert "may have begun" in world.text and "Attach no volume" in world.text and "status" in world.text


@pytest.mark.parametrize("execution", ["EXECUTE_IN_PROGRESS", "EXECUTE_COMPLETE"])
def test_a_run_whose_first_answer_was_lost_is_followed_to_its_end(world, execution):
    _replacement(world, "stopped")
    _expect_volume(world, _volume("available"))
    world.cloud.lost("deployer", "cfn", "execute_change_set", TIMEOUT)
    _expect_state(world, execution, "UPDATE_IN_PROGRESS", updated=WHEN)
    expect_host(world, "UPDATE_COMPLETE", updated=WHEN)
    assert world.tool("replace-host", "--execute", CHANGE_SET) == 0
    world.cloud.all_used()
    assert "Done" in world.text and ATTACH not in world.text


def test_a_start_that_never_reached_aws_leaves_the_way_back(world):
    _replacement(world, "stopped")
    _expect_volume(world, _volume("available"))
    world.cloud.lost("deployer", "cfn", "execute_change_set", TIMEOUT)
    _expect_state(world, "AVAILABLE")
    assert world.tool("replace-host", "--execute", CHANGE_SET) == 3
    world.cloud.all_used()
    assert ATTACH in world.text and START in world.text
    assert world.naps                                                               # AWS gets a moment to begin before it is asked
    assert "cannot be reached" in world.text                                         # the cause is the lost answer, and it is said


@pytest.mark.parametrize("during", ["the pause", "the look at the stack", "the look at the plan"])
def test_ctrl_c_while_a_lost_start_is_looked_at_never_says_to_attach_the_volume(world, during):
    from deploy.aws import __main__ as tool

    _replacement(world, "stopped")
    _expect_volume(world, _volume("available"))
    app, client, stopped = world.app(), world.cloud.on("deployer", "cfn").client, []

    def stop(*_, **__):
        stopped.append(during)
        raise KeyboardInterrupt

    def lose(**_):
        if during == "the pause":
            app.sleep = stop
        else:
            setattr(client, {"the look at the stack": "describe_stacks", "the look at the plan": "describe_change_set"}[during], stop)
        raise TIMEOUT

    client.execute_change_set = lose
    if during == "the look at the plan":
        expect_host(world, PinnedAmiId=IMAGE)
    world.lines.clear()
    assert tool.main(["replace-host", "--execute", CHANGE_SET], app=app) == 3
    world.cloud.all_used()
    assert stopped == [during]
    assert ATTACH not in world.text and START not in world.text
    assert "may have begun" in world.text and "Attach no volume" in world.text


def test_ctrl_c_while_the_run_is_followed_never_says_to_attach_the_volume(world):
    from deploy.aws import __main__ as tool

    _replacement(world, "stopped")
    _expect_volume(world, _volume("available"))
    world.cloud.on("deployer", "cfn").add_response("execute_change_set", {})
    app = world.app()
    app.sleep = lambda _seconds: (_ for _ in ()).throw(KeyboardInterrupt)
    world.lines.clear()
    assert tool.main(["replace-host", "--execute", CHANGE_SET], app=app) == 3
    world.cloud.all_used()
    assert "at work" in world.text and "status" in world.text and ATTACH not in world.text and START not in world.text


def test_a_run_that_ends_in_an_unknown_state_never_says_to_attach_the_volume(world):
    _replacement(world, "stopped")
    _expect_volume(world, _volume("available"))
    world.cloud.on("deployer", "cfn").add_response("execute_change_set", {})
    expect_host(world, "UPDATE_ROLLBACK_FAILED", updated=WHEN)
    _expect_events(world, "deployer", "solace-staging", [("Instance", "CREATE_FAILED", "no room")], start="UPDATE_IN_PROGRESS")
    assert world.tool("replace-host", "--execute", CHANGE_SET) == 1
    world.cloud.all_used()
    assert "UPDATE_ROLLBACK_FAILED" in world.text and ATTACH not in world.text and "Attach no volume" in world.text


def test_a_run_that_cannot_be_followed_says_to_leave_the_volume_alone(world):
    _replacement(world, "stopped")
    _expect_volume(world, _volume("available"))
    cfn = world.cloud.on("deployer", "cfn")
    cfn.add_response("execute_change_set", {})
    for _ in range(10):
        cfn.add_client_error("describe_stacks", "Throttling", "slow down")
    assert world.tool("replace-host", "--execute", CHANGE_SET) == 1
    assert ATTACH not in world.text and "Attach no volume" in world.text and "status" in world.text


@pytest.mark.parametrize("fails", ["the detach", "the look", "slowly", "ctrl-c"])
def test_a_volume_that_does_not_come_free_leaves_the_way_back(world, fails):
    from deploy.aws import stacks

    _replacement(world, "stopped")
    ec2 = world.cloud.on("deployer", "ec2")
    _expect_volume(world, _volume("in-use", INSTANCE))
    if fails == "the detach":
        ec2.add_client_error("detach_volume", "RequestLimitExceeded", "slow down")
    else:
        ec2.add_response("detach_volume", {"State": "detaching"})
    if fails == "the look":
        ec2.add_client_error("describe_volumes", "RequestLimitExceeded", "slow down")
    if fails == "slowly":
        for _ in range(stacks.PLAN_POLLS):
            ec2.add_response("describe_volumes", _volume("in-use", INSTANCE))
    app = world.app()
    if fails == "ctrl-c":
        app.sleep = lambda _seconds: (_ for _ in ()).throw(KeyboardInterrupt)
    world.lines.clear()
    from deploy.aws import __main__ as tool
    assert tool.main(["replace-host", "--execute", CHANGE_SET], app=app) == 3
    world.cloud.all_used()
    assert f"{ATTACH} --volume-id {VOLUME} --instance-id {INSTANCE} --device /dev/sdf" in world.text and START in world.text


@pytest.mark.parametrize("fails_at", ["start", "end"])
def test_a_replacement_that_fails_says_how_the_old_host_gets_its_data_back(world, fails_at):
    _replacement(world, "stopped")
    cfn, ec2 = world.cloud.on("deployer", "cfn"), world.cloud.on("deployer", "ec2")
    cfn.add_response("describe_stack_resource", {"StackResourceDetail": {
        "LogicalResourceId": "DataVolume", "PhysicalResourceId": VOLUME, "ResourceType": "AWS::EC2::Volume",
        "LastUpdatedTimestamp": WHEN, "ResourceStatus": "CREATE_COMPLETE"}})
    ec2.add_response("describe_volumes", _volume("available"))          # an earlier try has detached it: no second call
    if fails_at == "start":
        cfn.add_client_error("execute_change_set", "InvalidChangeSetStatus", "no")
        _expect_state(world, "OBSOLETE")
    else:
        cfn.add_response("execute_change_set", {})
        expect_host(world, "UPDATE_ROLLBACK_COMPLETE", updated=WHEN)
        _expect_events(world, "deployer", "solace-staging", [("Instance", "CREATE_FAILED", "no room")], start="UPDATE_IN_PROGRESS")
    assert world.tool("replace-host", "--execute", CHANGE_SET) == (3 if fails_at == "start" else 1)
    world.cloud.all_used()
    assert f"ec2 attach-volume --volume-id {VOLUME} --instance-id {INSTANCE} --device /dev/sdf" in world.text


def test_a_sign_in_that_failed_is_not_tried_again(world):
    from deploy.aws import calls

    asked = []

    def refused(who, profile):
        asked.append(who)
        raise calls.Stop("no connection to AWS")

    world.cloud.connect = refused
    app = world.app()
    for _ in range(3):
        with pytest.raises(calls.Stop, match="no connection"):
            app.aws("deployer")
    assert asked == ["deployer"]


def test_a_machine_that_had_the_volume_before_does_not_hold_it(world):
    _replacement(world, "stopped")
    volume = _volume("available", "i-0fffffffffffffff0")
    volume["Volumes"][0]["Attachments"][0]["State"] = "detached"
    _expect_volume(world, volume)
    world.cloud.on("deployer", "cfn").add_response("execute_change_set", {})
    expect_host(world, "UPDATE_COMPLETE", updated=WHEN)
    assert world.tool("replace-host", "--execute", CHANGE_SET) == 0
    world.cloud.all_used()


def test_a_volume_of_another_host_is_not_touched(world):
    _replacement(world, "stopped")
    world.cloud.on("deployer", "cfn").add_response("describe_stack_resource", {"StackResourceDetail": {
        "LogicalResourceId": "DataVolume", "PhysicalResourceId": VOLUME, "ResourceType": "AWS::EC2::Volume",
        "LastUpdatedTimestamp": WHEN, "ResourceStatus": "CREATE_COMPLETE"}})
    world.cloud.on("deployer", "ec2").add_response("describe_volumes", _volume("in-use", "i-0fffffffffffffff0"))
    assert world.tool("replace-host", "--execute", CHANGE_SET) == 3
    assert "another machine" in world.text
    world.cloud.all_used()


def _flows() -> dict:
    """Whole runs of the commands, as the tests around here drive them."""
    return {"stack grant": test_the_grant_is_planned_after_the_look_for_older_roles,
            "stack mail": test_execute_runs_the_plan_that_was_shown_and_waits_for_the_end,
            "stack host": test_the_state_of_before_is_not_read_as_the_end_of_an_update,
            "stack watch": _run_the_watch,
            "replace-host": test_the_data_volume_is_free_before_the_new_host_is_made,
            "replace-host ": lambda world: test_a_replacement_that_fails_says_how_the_old_host_gets_its_data_back(world, "end")}


@pytest.mark.parametrize("command", _flows(), ids=lambda name: name + ("(fails)" if name.endswith(" ") else ""))
def test_the_dry_run_names_every_call_that_the_command_then_makes(world, command):
    _flows()[command](world)
    made = set(world.cloud.asked)
    assert len(made) > 3
    assert world.tool(*command.split()) == 0
    assert [name for name in sorted(made) if not re.search(rf":{name}\b", world.text)] == []


# --------------------------------------------------------------------------- the grant check and the models


def test_the_table_of_the_grant_check_is_what_the_policies_say():
    from deploy.aws import stacks

    assert {row.expected for row in stacks.GRANT_TABLE} == {"allowed", "implicitDeny", "explicitDeny"}
    wrong = [(row, action) for row in stacks.GRANT_TABLE for action in row.actions
             if decide(deployer_policies(), action, row.resource, dict(row.context)) != row.expected]
    assert wrong == []
    actions = {action for row in stacks.GRANT_TABLE for action in row.actions}
    assert {"iam:PutRolePermissionsBoundary", "iam:CreatePolicyVersion", "s3:BypassGovernanceRetention", "kms:PutKeyPolicy",
            "cloudformation:CreateStack", "ssm:StartSession", "iam:PassRole"} <= actions


def expect_simulation(world, answer=lambda row, action: row.expected):
    from deploy.aws import stacks

    for row in stacks.GRANT_TABLE:
        world.cloud.on("deployer", "iam").add_response("simulate_principal_policy", {"EvaluationResults": [
            {"EvalActionName": a, "EvalResourceName": row.resource, "EvalDecision": answer(row, a)} for a in row.actions]}, {
            "PolicySourceArn": DEPLOYER_ARN, "ActionNames": list(row.actions), "ResourceArns": [row.resource],
            "ContextEntries": [{"ContextKeyName": k, "ContextKeyValues": [v], "ContextKeyType": "string"} for k, v in row.context]})


def test_check_grant_passes_only_when_every_answer_is_the_expected_one(world):
    world.cloud.signed_in("deployer")
    expect_simulation(world)
    assert world.tool("check-grant") == 0
    world.cloud.all_used()


def test_check_grant_names_a_right_that_is_missing_or_too_much(world):
    world.cloud.signed_in("deployer")
    expect_simulation(world, lambda row, action: {"ssm:StartSession": "implicitDeny", "iam:CreatePolicyVersion": "allowed"}.get(
        action, row.expected))
    assert world.tool("check-grant") == 1
    assert re.search(r"missing.*ssm:StartSession", world.text) and re.search(r"too much.*iam:CreatePolicyVersion", world.text)


def test_check_grant_does_not_pass_without_an_answer(world):
    from deploy.aws import stacks

    world.cloud.signed_in("deployer")
    for row in stacks.GRANT_TABLE:          # AWS leaves the last action of each question out
        world.cloud.on("deployer", "iam").add_response("simulate_principal_policy", {"EvaluationResults": [
            {"EvalActionName": a, "EvalResourceName": row.resource, "EvalDecision": row.expected} for a in row.actions[:-1]]})
    assert world.tool("check-grant") == 1
    assert world.text.count("no answer") == len(stacks.GRANT_TABLE)


def _expect_models(world):
    bedrock = _expect_foundation_models(world)
    bedrock.add_response("list_inference_profiles", {"inferenceProfileSummaries": [
        _profile("us.anthropic.synthetic-model-v1:0"), _profile("us.other.model-v1:0")]})
    return bedrock


MODEL, MODEL_ARN = "anthropic.synthetic-model-v1:0", "arn:aws:bedrock:us-east-1::foundation-model/anthropic.synthetic-model-v1:0"


def _expect_foundation_models(world):
    bedrock = world.cloud.on("deployer", "bedrock")
    bedrock.add_response("list_foundation_models", {"modelSummaries": [
        {"modelId": MODEL, "modelArn": MODEL_ARN, "modelLifecycle": {"status": "ACTIVE"}}]}, {"byProvider": "anthropic"})
    return bedrock


def _profile(name):
    return {"inferenceProfileName": name, "inferenceProfileId": name, "status": "ACTIVE", "type": "SYSTEM_DEFINED",
            "inferenceProfileArn": f"arn:aws:bedrock:us-east-1:{ACCOUNT}:inference-profile/{name}",
            "models": [{"modelArn": f"arn:aws:bedrock:{region}::foundation-model/{name.removeprefix('us.')}"} for region in ("us-east-1", "us-west-2")]}


def test_models_lists_what_the_account_offers(world):
    world.cloud.signed_in("deployer")
    _expect_models(world)
    assert world.tool("models") == 0
    assert "us.anthropic.synthetic-model-v1:0" in world.text and "ACTIVE" in world.text and "us.other" not in world.text


def test_models_prints_the_two_settings_of_a_profile(world):
    name = "us.anthropic.synthetic-model-v1:0"
    world.cloud.signed_in("deployer")
    _expect_foundation_models(world)
    world.cloud.on("deployer", "bedrock").add_response("get_inference_profile", _profile(name), {"inferenceProfileIdentifier": name})
    assert world.tool("models", "--profile-id", name) == 0
    lines = [line for line in world.text.splitlines() if re.match(r"bedrock_model|  - ", line)]
    values = yaml.safe_load("\n".join(lines))
    # the profile itself and the model of every Region that it routes to
    assert values == {"bedrock_model_id": name, "bedrock_model_arns": [
        _profile(name)["inferenceProfileArn"], *[m["modelArn"] for m in _profile(name)["models"]]]}


def test_models_prints_the_two_settings_of_a_model_without_a_profile(world):
    """`models --try` and `preflight` send the owner here with the id of a model too."""
    world.cloud.signed_in("deployer")
    _expect_foundation_models(world)
    assert world.tool("models", "--profile-id", MODEL) == 0
    world.cloud.all_used()
    lines = [line for line in world.text.splitlines() if re.match(r"bedrock_model|  - ", line)]
    assert yaml.safe_load("\n".join(lines)) == {"bedrock_model_id": MODEL, "bedrock_model_arns": [MODEL_ARN]}


@pytest.mark.parametrize("code", ["ResourceNotFoundException", "ValidationException"])
def test_an_id_that_the_account_does_not_offer_points_to_the_list(world, code):
    world.cloud.signed_in("deployer")
    _expect_foundation_models(world).add_client_error("get_inference_profile", code, "no")
    assert world.tool("models", "--profile-id", "other.model-v1:0") == 3
    assert "other.model-v1:0" in world.text and world.text.rstrip().endswith("-m deploy.aws models")


def test_a_profile_that_may_not_be_read_is_not_called_unknown(world):
    world.cloud.signed_in("deployer")
    _expect_foundation_models(world).add_client_error("get_inference_profile", "AccessDeniedException", "no")
    assert world.tool("models", "--profile-id", "us.anthropic.synthetic-model-v1:0") == 3
    assert "check-grant" in world.text and "offers no" not in world.text


def _guide_calls():
    """The four calls of DEPLOY.md 0.4 as the CLI would send them: (the room for the answer, the options of the shell function)."""
    part = aws_file("DEPLOY.md").split("### 0.4 The model check", 1)[1].split("\n### ", 1)[0]
    (ask,) = re.findall(r"^ask\(\) \{.*?^\}$", part, re.M | re.S)
    texts = {name: json.loads(re.search(rf"--{name} '(.+?)'", ask)[1]) for name in ("system", "messages")}
    return [int(room) for room in re.findall(r"^ask (\d+) ", part, re.M)], texts


def _answers(world, *found, effort="low", codes=()):
    rooms, texts = _guide_calls()
    for room, (stop, latency) in zip(rooms, found, strict=True):
        extra = {"additionalModelRequestFields": {"output_config": {"effort": effort}}} if effort else {}
        world.cloud.on("admin", "runtime").add_response("converse", {
            "output": {"message": {"role": "assistant", "content": [{"text": "{}"}]}}, "stopReason": stop,
            "usage": {"inputTokens": 5, "outputTokens": 1, "totalTokens": 6}, "metrics": {"latencyMs": latency}},
            {"modelId": PROFILE_ID, **texts, "inferenceConfig": {"maxTokens": room}, **extra})


PROFILE_ID = "us.anthropic.synthetic-model-v1:0"


@pytest.mark.parametrize("effort", ["low", ""])
def test_a_try_of_a_model_makes_the_four_calls_of_the_guide(world, effort):
    """In the shape of our client: a model that thinks spends the room for the answer on its reasoning."""
    world.settings(bedrock_effort=effort)
    world.cloud.signed_in("admin")
    _answers(world, *[("end_turn", 900)] * 4, effort=effort)
    assert _guide_calls()[0] == [2100, 2300, 2500, 3024]
    assert world.tool("models", "--try", PROFILE_ID, "--apply") == 0
    world.cloud.all_used()
    assert "FAILED" not in world.text and world.text.count("end_turn") == 4 and "stack host" in world.text


@pytest.mark.parametrize(("found", "said"), [
    ([("max_tokens", 900), *[("end_turn", 900)] * 3], "max_tokens"),       # no room for an answer
    ([("end_turn", 900)] * 3 + [("guardrail_intervened", 900)], "guardrail_intervened"),
    ([("end_turn", 900), ("end_turn", 1600), *[("end_turn", 900)] * 2], "1500"),            # the safety assessor would give up
])
def test_a_model_that_does_not_end_its_answer_in_time_has_failed(world, found, said):
    world.cloud.signed_in("admin")
    _answers(world, *found)
    assert world.tool("models", "--try", PROFILE_ID, "--apply") == 1
    world.cloud.all_used()                                                          # all four are made: the owner sees every reason at once
    assert "FAILED" in world.text and said in world.text and "bedrock_effort" in world.text and "Next: put it" not in world.text


def test_an_effort_that_the_model_does_not_take_is_named(world):
    world.cloud.signed_in("admin")
    world.cloud.on("admin", "runtime").add_client_error("converse", "ValidationException", "output_config.effort: Extra inputs are not permitted")
    assert world.tool("models", "--try", PROFILE_ID, "--apply") == 1
    assert "FAILED" in world.text and "bedrock_effort" in world.text and "leave it empty" in world.text


@pytest.mark.parametrize("code", ["ResourceNotFoundException", "AccessDeniedException"])
def test_a_model_that_is_not_open_yet_points_to_the_form_of_the_console(world, code):
    world.cloud.signed_in("admin")
    world.cloud.on("admin", "runtime").add_client_error("converse", code, "Model use case details have not been submitted")
    assert world.tool("models", "--try", "us.anthropic.synthetic-model-v1:0", "--apply") == 1
    assert "use case" in world.text and "Marketplace" in world.text and "Model catalog" in world.text


# --------------------------------------------------------------------------- the mail login


def test_the_smtp_password_follows_the_documented_steps():
    """The value comes from the script on docs.aws.amazon.com/ses/latest/dg/smtp-credentials.html, run by hand."""
    from deploy.aws import sops_shell

    assert sops_shell.smtp_password("synthetic-secret-of-the-test-vector") == "BPkU/AsAl4lORhrzPsJNv5RMoaaoHpCga9Ppo7wJVJap"


KEY_ID = "AKIAEXAMPLEEXAMPLE01"


@pytest.fixture
def mail_world(world):
    (world.root / "deploy/secrets").mkdir(parents=True)
    (world.root / "deploy/secrets/staging.sops.yaml").write_text("encrypted: yes\n", encoding="utf-8")
    (world.home / "solace-keys").mkdir()
    (world.home / "solace-keys/staging.agekey").write_text("synthetic\n", encoding="utf-8")
    world.cloud.signed_in("admin")
    return world


def _expect_keys(world, *ids):
    world.cloud.on("admin", "iam").add_response("list_access_keys", {"AccessKeyMetadata": [
        {"UserName": "solace-staging-mail-sender", "AccessKeyId": i, "Status": "Active"} for i in ids], "IsTruncated": False},
        {"UserName": "solace-staging-mail-sender"})


def _expect_new_key(world):
    world.cloud.on("admin", "iam").add_response("create_access_key", {"AccessKey": {
        "UserName": "solace-staging-mail-sender", "AccessKeyId": KEY_ID, "Status": "Active", "SecretAccessKey": SENTINEL}},
        {"UserName": "solace-staging-mail-sender"})


def _nothing_leaked(world):
    from deploy.aws import sops_shell

    password = sops_shell.smtp_password(SENTINEL)
    arguments = json.dumps([argv for argv, _ in world.ran])
    files = b"".join(p.read_bytes() for p in (*world.home.rglob("*"), *world.root.rglob("*")) if p.is_file())
    for secret in (SENTINEL, password):
        assert secret not in world.text and secret not in arguments and secret.encode() not in files
    return password


def test_the_mail_login_goes_through_a_pipe_and_nowhere_else(mail_world):
    world = mail_world
    _expect_keys(world, "AKIAEXAMPLEEXAMPLE00")
    _expect_new_key(world)
    assert world.tool("smtp-credentials", "--apply") == 0
    world.cloud.all_used()
    password = _nothing_leaked(world)
    piped = [data for _, data in world.ran if data]
    assert piped == [f"{json.dumps(KEY_ID)}\n{json.dumps(password)}\n".encode()]
    store = next(argv for argv, data in world.ran if data)
    assert store[:2] == ["/bin/docker", "run"] and "-i" in store and "none" in store and "solace/sops-tools" in store
    mounts = [store[i + 1] for i, part in enumerate(store) if part == "--mount"]
    assert mounts == [f"type=bind,src={world.root / 'deploy/secrets'},dst=/secrets",
                      f"type=bind,src={world.home / 'solace-keys/staging.agekey'},dst=/keys/env.agekey,readonly"]
    assert "AKIAEXAMPLEEXAMPLE00" in world.text and "--status Inactive" in world.text      # the old key is still good
    assert "no host yet" in world.text


def test_the_file_is_opened_before_a_key_is_made(mail_world):
    world = mail_world
    world.answers.append((lambda argv: "run" in argv, done(1)))
    _expect_keys(world)
    assert world.tool("smtp-credentials", "--apply") == 3
    world.cloud.all_used()                                                          # no create_access_key
    assert "staging.agekey" in world.text


@pytest.mark.parametrize("failure", [done(1), KeyboardInterrupt, OSError])
def test_a_key_that_could_not_be_stored_is_switched_off(mail_world, failure):
    world = mail_world

    def answer(argv, options):
        if not options.get("input"):
            return done()
        if isinstance(failure, subprocess.CompletedProcess):
            return failure
        raise failure(SENTINEL)

    world.answers.append((lambda argv: "run" in argv, answer))
    _expect_keys(world)
    _expect_new_key(world)
    world.cloud.on("admin", "iam").add_response("update_access_key", {}, {
        "UserName": "solace-staging-mail-sender", "AccessKeyId": KEY_ID, "Status": "Inactive"})
    assert world.tool("smtp-credentials", "--apply") == 3
    world.cloud.all_used()
    _nothing_leaked(world)
    assert "switched off" in world.text


@pytest.mark.parametrize("switched_off", [True, False])
@pytest.mark.parametrize("failure", [None, KeyboardInterrupt])
def test_a_login_that_was_written_before_the_failure_does_not_stay_in_the_file(mail_world, failure, switched_off):
    """The container is not tied to its client: it can write the file although the client failed or was ended."""
    world, target = mail_world, mail_world.root / "deploy/secrets/staging.sops.yaml"
    order = []

    def answer(argv, options):
        order.append(argv[1])
        if argv[1] == "rm":                     # what the container did until it was ended
            target.write_bytes(b"encrypted: with the new login\n")
        if options.get("input"):
            target.write_bytes(b"encrypted: half of the new lo")
            if failure:
                raise failure
            return done(1)
        return done()

    world.answers.append((lambda argv: argv[1] in ("run", "rm"), answer))
    _expect_keys(world)
    _expect_new_key(world)
    iam, asked = world.cloud.on("admin", "iam"), {"UserName": "solace-staging-mail-sender", "AccessKeyId": KEY_ID, "Status": "Inactive"}
    if switched_off:
        iam.add_response("update_access_key", {}, asked)
    else:
        iam.add_client_error("update_access_key", "ServiceFailure", "no", expected_params=asked)
    assert world.tool("smtp-credentials", "--apply") == 3
    world.cloud.all_used()
    assert target.read_bytes() == b"encrypted: yes\n" and "as it was before" in world.text
    assert ("STILL ACTIVE" in world.text) != switched_off
    # the container is ended by its name before the file is looked at
    assert order == ["run", "run", "rm"]
    store, ended = (next(argv for argv, data in world.ran if data), world.ran[-1][0])
    assert ended == ["/bin/docker", "rm", "--force", store[store.index("--name") + 1]]


def test_a_file_that_cannot_be_put_back_is_said_and_must_not_be_committed(mail_world, monkeypatch):
    world, target = mail_world, mail_world.root / "deploy/secrets/staging.sops.yaml"

    def answer(argv, options):
        if options.get("input"):
            target.write_bytes(b"encrypted: with the new login\n")
            return done(1)
        return done()

    def refused(self, data):
        raise PermissionError(13, "no")

    world.answers.append((lambda argv: "run" in argv, answer))
    _expect_keys(world)
    _expect_new_key(world)
    world.cloud.on("admin", "iam").add_response("update_access_key", {})
    monkeypatch.setattr(type(target), "write_bytes", lambda self, data, real=type(target).write_bytes: (
        refused(self, data) if data == b"encrypted: yes\n" else real(self, data)))
    assert world.tool("smtp-credentials", "--apply") == 3
    assert "as it was before" not in world.text and "Do not commit" in world.text and "git restore" in world.text


def test_a_key_that_cannot_be_switched_off_is_said_loudly(mail_world):
    world = mail_world
    world.answers.append((lambda argv: "run" in argv, lambda argv, options: done(1 if options.get("input") else 0)))
    _expect_keys(world)
    _expect_new_key(world)
    world.cloud.on("admin", "iam").add_client_error("update_access_key", "ServiceFailure", "no")
    assert world.tool("smtp-credentials", "--apply") == 3
    assert "STILL ACTIVE" in world.text and KEY_ID in world.text and "update-access-key" in world.text
    _nothing_leaked(world)


def test_ctrl_c_twice_still_puts_the_file_back_and_switches_the_key_off(mail_world):
    world, target, pressed = mail_world, mail_world.root / "deploy/secrets/staging.sops.yaml", []

    def answer(argv, options):
        if options.get("input"):
            target.write_bytes(b"encrypted: half of the new lo")
        if options.get("input") or argv[1] == "rm":
            pressed.append(argv[1])
            raise KeyboardInterrupt
        return done()

    world.answers.append((lambda argv: argv[1] in ("run", "rm"), answer))
    _expect_keys(world)
    _expect_new_key(world)
    world.cloud.on("admin", "iam").add_response("update_access_key", {})
    assert world.tool("smtp-credentials", "--apply") == 3
    world.cloud.all_used()
    assert pressed == ["run", "rm"] and target.read_bytes() == b"encrypted: yes\n" and "switched off" in world.text


def test_ctrl_c_while_the_key_is_switched_off_says_that_it_is_still_good(mail_world):
    world = mail_world
    world.answers.append((lambda argv: "run" in argv, lambda argv, options: done(1 if options.get("input") else 0)))
    _expect_keys(world)
    _expect_new_key(world)
    world.cloud.lost("admin", "iam", "update_access_key", KeyboardInterrupt())
    assert world.tool("smtp-credentials", "--apply") == 3
    world.cloud.all_used()
    assert "STILL ACTIVE" in world.text and KEY_ID in world.text and "update-access-key" in world.text


@pytest.mark.parametrize("statuses", [("Active", "Active"), ("Active", "Inactive"), ("Inactive", "Active"), ("Inactive", "Inactive")], ids="-".join)
def test_two_keys_never_wait_for_a_mail_that_cannot_come(mail_world, statuses):
    """Before the first host no mail arrives, and with two keys that are off none can: the way on must not depend on one."""
    world = mail_world
    world.cloud.on("admin", "iam").add_response("list_access_keys", {"AccessKeyMetadata": [
        {"UserName": "solace-staging-mail-sender", "AccessKeyId": f"AKIAEXAMPLEEXAMPLE0{n}", "Status": status}
        for n, status in enumerate(statuses)], "IsTruncated": False})
    assert world.tool("smtp-credentials", "--apply") == 3
    world.cloud.all_used()
    assert "delete-access-key" in world.text
    if "Active" in statuses:
        assert "no host yet" in world.text and "arrive" in world.text       # both cases, each with its own way on
        if "Inactive" not in statuses:      # said before the steps, and again at the step that would wait
            assert "go to step 3 with one of them" in world.text and world.text.count("no host yet") == 2
    else:
        assert "arrive" not in world.text and "now" in world.text
        assert "--access-key-id AKIAEXAMPLEEXAMPLE00 --profile" in world.text and "sends no crisis mail" in world.text
        # and what ends that: the whole command, and what to put into it
        assert "commit the file" in world.text and "-m deploy.aws ship --rev COMMIT --apply" in world.text
        assert "git log -1" in world.text and "base backup" in world.text


def test_two_keys_leave_no_room_for_a_third(mail_world):
    world = mail_world
    _expect_keys(world, "AKIAEXAMPLEEXAMPLE00", "AKIAEXAMPLEEXAMPLE02")
    assert world.tool("smtp-credentials", "--apply") == 3
    assert "delete-access-key" in world.text
    world.cloud.all_used()
    # which one is in use, then the step that can be undone, then the one that cannot
    order = [world.text.index(part) for part in ("EMAIL_SMTP_USERNAME", "Last used", "--status Inactive", "delete-access-key")]
    assert order == sorted(order) and "secrets-shell" in world.text and "still arrives" in world.text


def test_of_two_keys_the_one_that_is_switched_off_is_the_one_to_delete(mail_world):
    world = mail_world
    world.cloud.on("admin", "iam").add_response("list_access_keys", {"AccessKeyMetadata": [
        {"UserName": "solace-staging-mail-sender", "AccessKeyId": f"AKIAEXAMPLEEXAMPLE0{n}", "Status": status}
        for n, status in ((0, "Active"), (2, "Inactive"))], "IsTruncated": False})
    assert world.tool("smtp-credentials", "--apply") == 3
    assert "--access-key-id AKIAEXAMPLEEXAMPLE02 --profile" in world.text and "--access-key-id AKIAEXAMPLEEXAMPLE00" not in world.text


@pytest.mark.parametrize("gone", ["deploy/secrets/staging.sops.yaml", "solace-keys/staging.agekey"])
def test_without_the_file_or_the_key_no_key_is_made(mail_world, gone):
    world = mail_world
    path = world.root / gone if gone.startswith("deploy") else world.home / gone
    path.unlink()
    assert world.tool("smtp-credentials", "--apply") == 3
    assert path.name in world.text and world.cloud.profiles == []


SOPS_STUB = """#!/bin/sh
case "$1" in
  decrypt) grep -q synthetic "$SOPS_AGE_KEY_FILE" && cat "$2" ;;
  set) [ "$2" = --value-stdin ] || exit 9
       echo "$*" >> "$RECORD"
       value=$(cat); [ "$FAIL" = "$4" ] && exit 1
       echo "$4=$value" >> "$3" ;;
esac
"""


def _in_a_sandbox(script: str, base: Path, names: dict[str, Path]) -> str:
    for inside, outside in names.items():
        script = script.replace(inside, str(outside))
    return script


@pytest.mark.skipif(os.name != "posix", reason="the script runs in a Linux container")
@pytest.mark.parametrize("fail", ["", '["EMAIL_SMTP_PASSWORD"]'])
def test_the_script_of_the_container_changes_both_values_or_none(tmp_path, fail):
    from deploy.aws import sops_shell

    for name in ("bin", "secrets", "keys", "memory"):
        (tmp_path / name).mkdir()
    (tmp_path / "bin/sops").write_text(SOPS_STUB, encoding="utf-8")
    (tmp_path / "bin/sops").chmod(0o755)
    (tmp_path / "keys/env.agekey").write_text("synthetic\n", encoding="utf-8")
    target = tmp_path / "secrets/staging.sops.yaml"
    target.write_text("before\n", encoding="utf-8")
    names = {"/secrets": tmp_path / "secrets", "/keys": tmp_path / "keys", "/run/solace": tmp_path / "memory"}
    env = {"PATH": f"{tmp_path / 'bin'}:/usr/bin:/bin", "RECORD": str(tmp_path / "record"), "FAIL": fail}
    run = subprocess.run(["sh", "-euc", _in_a_sandbox(sops_shell.STORE, tmp_path, names), "sh", "staging.sops.yaml"], env=env,
                         input=b'"the-user"\n"the-password"\n', capture_output=True)
    assert (run.returncode == 0) == (not fail), run.stderr
    after = target.read_text(encoding="utf-8")
    assert after == ("before\n" if fail else 'before\n["EMAIL_SMTP_USERNAME"]="the-user"\n["EMAIL_SMTP_PASSWORD"]="the-password"\n')
    assert "the-password" not in (tmp_path / "record").read_text(encoding="utf-8") and run.stdout == b""


# --------------------------------------------------------------------------- the shell for the secrets


def test_the_secrets_shell_has_no_network_and_takes_paths_with_spaces(world):
    assert world.tool("secrets-shell") == 0
    build, run = (argv for argv, _ in world.ran)
    assert build[:2] == ["/bin/docker", "build"] and build[-1] == str(world.root) and "solace/sops-tools" in build
    assert run[run.index("--network") + 1] == "none" and "-it" in run and "--rm" in run
    mounts = [run[i + 1] for i, part in enumerate(run) if part == "--mount"]
    assert mounts == [f"type=bind,src={world.root},dst=/src", f"type=bind,src={world.home / 'solace-keys'},dst=/keys"]
    # an image of that name from the internet would get the keys
    assert run[run.index("--pull") + 1] == "never"
    assert "-v" not in run and (world.home / "solace-keys").is_dir()
    memory = [run[i + 1] for i, part in enumerate(run) if part == "--tmpfs"]
    # the second one is for the recovery from an escrow bundle (docs/runbooks/secrets.md)
    assert [one.split(",")[0] for one in memory] == ["/run/solace:mode=0700", "/plain:mode=0700"]
    assert "SOPS_AGE_KEY_FILE=/run/solace/staging.agekey" in run


@pytest.mark.parametrize(("path", "expected"), [
    (PureWindowsPath(r"C:\Users\First Last\solace-keys"), r"type=bind,src=C:\Users\First Last\solace-keys,dst=/keys"),
    (PureWindowsPath(r"D:\Work, new\repo"), '"type=bind","src=D:\\Work, new\\repo","dst=/keys"'),
])
def test_a_mount_keeps_a_drive_letter_a_space_and_a_comma(path, expected):
    import csv

    from deploy.aws import sops_shell

    made = sops_shell.mount(path, "/keys")
    # docker reads the value as one line of CSV
    assert next(csv.reader([made])) == next(csv.reader([expected]))


def test_a_failed_build_starts_no_shell(world):
    world.answers.append((lambda argv: "build" in argv, done(1)))
    assert world.tool("secrets-shell") == 3
    assert len(world.ran) == 1 and "Docker" in world.text


@pytest.mark.skipif(os.name != "posix" or shutil.which("bash") is None, reason="the script runs in a Linux container")
def test_the_keys_are_copied_into_memory_for_their_owner_only(tmp_path):
    from deploy.aws import sops_shell

    (tmp_path / "keys").mkdir()
    (tmp_path / "memory").mkdir()
    for name in ("staging.agekey", "escrow.pem"):       # Docker Desktop shows every file of Windows with mode 0777
        (tmp_path / "keys" / name).write_text("synthetic\n", encoding="utf-8")
        (tmp_path / "keys" / name).chmod(0o777)
    names = {"/keys": tmp_path / "keys", "/run/solace": tmp_path / "memory"}
    script = _in_a_sandbox(sops_shell.SHELL, tmp_path, names)
    assert script.rstrip().endswith("exec bash")
    script = script.replace("exec bash", "bash -c 'load_keys && load_keys'")       # again after a new key was made
    run = subprocess.run(["bash", "-euc", script], capture_output=True, text=True, env={"PATH": os.environ["PATH"]})
    assert run.returncode == 0, run.stderr
    for name in ("staging.agekey", "escrow.pem"):
        assert (tmp_path / "memory" / name).stat().st_mode & 0o777 == 0o400


# --------------------------------------------------------------------------- ship


def _bringup_names() -> list[str]:
    text = (REPO / "docs/STAGING-BRINGUP.md").read_text(encoding="utf-8")
    block = next(b for b in re.findall(r"^```\n(.*?)^```$", text, re.M | re.S) if "SOLACE_SECRETS_DIR=" in b)
    return re.findall(r"^([A-Z][A-Z0-9_]*)=", block, re.M)


def test_the_settings_of_the_host_have_every_name_of_the_bringup_and_the_backup(world, tmp_path):
    from deploy.aws import settings, ship
    from deploy.env import scan_env_file

    text = ship.host_settings(settings.load(world.settings_file), OUTPUTS)
    values = dict(line.split("=", 1) for line in text.splitlines() if line and not line.startswith("#"))
    names = _bringup_names()
    names.insert(names.index("BEDROCK_MODEL_ID") + 1, "BEDROCK_EFFORT")            # DEPLOY.md 0.4; empty is the default of the product
    assert list(values) == [*names, "BACKUP_S3_URI", "BACKUP_KMS_KEY_ID", "BACKUP_RETENTION_DAYS"]
    assert values["BEDROCK_EFFORT"] == "low"
    path = tmp_path / "staging.env"
    path.write_text(text, encoding="utf-8")
    assert scan_env_file.main([str(path)]) == 0
    assert values["BACKUP_S3_URI"] == f"s3://{BACKUPS}/postgres" and values["BACKUP_KMS_KEY_ID"] == KMS
    assert values["BACKUP_RETENTION_DAYS"] == "33" and values["SOLACE_SECRETS_DIR"] == "/run/secrets/staging"
    assert values["EMAIL_SMTP_HOST"] == "email-smtp.us-east-1.amazonaws.com" and values["ENVIRONMENT"] == "staging"
    assert values["LLM_PHI_EGRESS_APPROVED"] == "false" and values["ENCRYPTION_KEY_ID"] == "k1"
    assert values["CORS_ALLOWED_ORIGINS"] == values["USER_SERVICE_FRONTEND_URL"] == "https://app.example.com"
    assert values["ALERTMANAGER_SMTP_SMARTHOST"] == "smtp.relay.example.com:587"


def test_the_host_works_without_a_language_model(world, tmp_path):
    from deploy.aws import settings, ship
    from deploy.env import scan_env_file

    world.settings(bedrock_model_id="", bedrock_model_arns=[], bedrock_effort="")
    path = tmp_path / "staging.env"
    path.write_text(ship.host_settings(settings.load(world.settings_file), OUTPUTS), encoding="utf-8")
    assert "BEDROCK_MODEL_ID=\n" in path.read_text(encoding="utf-8") and scan_env_file.main([str(path)]) == 0


BLOB = "b" * 40
ENCRYPTED = "ALERTMANAGER_SMTP_PASSWORD: ENC[AES256_GCM,data:synthetic]\n"          # SOPS leaves the names readable


@pytest.fixture
def ship_world(world, monkeypatch):
    from deploy import render_secrets

    (world.root / "deploy/secrets").mkdir(parents=True)
    (world.root / "deploy/secrets/staging.sops.yaml").write_text(ENCRYPTED, encoding="utf-8")
    world.checked = []

    def check(argv):
        world.checked.append(list(argv))
        return world.check_code

    world.check_code, world.kind, world.committed = 0, b"commit\n", BLOB
    monkeypatch.setattr(render_secrets, "main", check)

    def archive(argv, _options):
        Path(argv[argv.index("-o") + 1]).write_bytes(b"zip of the commit")
        return done()

    world.answers += [(lambda argv: "cat-file" in argv, lambda *_: done(out=world.kind)),
                      (lambda argv: "rev-parse" in argv, lambda *_: done(out=world.committed.encode() + b"\n")),
                      (lambda argv: "hash-object" in argv, done(out=BLOB.encode() + b"\n")),
                      (lambda argv: "archive" in argv, archive)]
    return world


def _expect_shipping(world, status="Success", output="kept from the old settings file: GOOGLE_OAUTH_CLIENT_ID", environment="staging"):
    world.cloud.signed_in("deployer")
    expect_host(world, environment=environment)
    ssm, s3 = world.cloud.on("deployer", "ssm"), world.cloud.on("deployer", "s3")
    ssm.add_response("describe_instance_information", {"InstanceInformationList": [{"InstanceId": INSTANCE, "PingStatus": "Online"}]},
                     {"Filters": [{"Key": "InstanceIds", "Values": [INSTANCE]}]})
    keys = [Seen(), Seen()]
    for key in keys:
        s3.add_response("put_object", {}, {"Bucket": BUCKET, "Key": key, "Body": ANY})
    parameters = Seen()
    ssm.add_response("send_command", {"Command": {"CommandId": "11111111-2222-3333-4444-555555555555"}}, {
        "DocumentName": "AWS-RunShellScript", "InstanceIds": [INSTANCE], "Parameters": parameters})
    for _ in range(2):
        ssm.add_response("get_command_invocation", {"Status": status, "StandardOutputContent": output, "StandardErrorContent": ""})
    return keys, parameters


def test_ship_without_a_flag_checks_here_and_calls_nothing(ship_world):
    world = ship_world
    assert world.tool("ship", "--rev", REV) == 0
    assert world.checked == [["--check", "--env", "staging", "--sops-file", str(world.root / "deploy/secrets/staging.sops.yaml")]]
    assert "s3:PutObject" in world.text and "--apply" in world.text and not [a for a, _ in world.ran if "archive" in a]


def test_the_dry_run_of_ship_names_every_call(ship_world):
    _expect_shipping(ship_world)
    assert ship_world.tool("ship", "--rev", REV, "--apply") == 0
    made = set(ship_world.cloud.asked)
    assert ship_world.tool("ship", "--rev", REV) == 0
    assert len(made) == 6 and [name for name in sorted(made) if not re.search(rf":{name}\b", ship_world.text)] == []


def test_the_dry_run_of_the_mail_login_names_every_call(mail_world):
    mail_world.answers.append((lambda argv: "run" in argv, lambda argv, options: done(1 if options.get("input") else 0)))
    _expect_keys(mail_world)
    _expect_new_key(mail_world)
    mail_world.cloud.on("admin", "iam").add_response("update_access_key", {})
    mail_world.tool("smtp-credentials", "--apply")
    made = set(mail_world.cloud.asked)
    assert mail_world.tool("smtp-credentials") == 0
    assert len(made) == 4 and [name for name in sorted(made) if not re.search(rf":{name}\b", mail_world.text)] == []


def test_ship_works_without_a_language_model_and_says_so(ship_world):
    ship_world.settings(bedrock_model_id="", bedrock_model_arns=[])
    _expect_shipping(ship_world)
    assert ship_world.tool("ship", "--rev", REV, "--apply") == 0
    ship_world.cloud.all_used()
    assert "without a language model" in ship_world.text


def test_ship_stops_when_the_settings_of_the_host_do_not_pass_the_scan(ship_world, monkeypatch):
    from deploy.env import scan_env_file

    scanned = []
    monkeypatch.setattr(scan_env_file, "main", lambda argv: scanned.append(argv) or 1)
    ship_world.cloud.signed_in("deployer")
    expect_host(ship_world)
    ship_world.cloud.on("deployer", "ssm").add_response("describe_instance_information", {"InstanceInformationList": [
        {"InstanceId": INSTANCE, "PingStatus": "Online"}]})
    assert ship_world.tool("ship", "--rev", REV, "--apply") == 3
    assert "not in order" in ship_world.text and "Nothing was sent" in ship_world.text
    assert scanned == [[str(ship_world.home / "solace-release" / f"{REV}-staging.env")]]
    ship_world.cloud.all_used()                                                     # and no upload
    assert "PutObject" not in ship_world.cloud.asked


@pytest.mark.parametrize(("step", "said", "never"), [
    ("cat-file", "no commit", "secrets-shell"),
    ("rev-parse", "does not hold the encrypted file deploy/secrets/staging.sops.yaml. Commit the file and ship that commit", "in this repository"),
    ("hash-object", "cannot read deploy/secrets/staging.sops.yaml", "in this repository"),
])
def test_each_question_to_git_that_fails_has_its_own_cause(ship_world, step, said, never):
    ship_world.answers.insert(0, (lambda argv: step in argv, done(128)))
    assert ship_world.tool("ship", "--rev", REV, "--apply") == 3
    assert said in ship_world.text and never not in ship_world.text and "Nothing was sent" in ship_world.text
    assert ship_world.cloud.profiles == []


def test_ship_sends_the_commit_and_the_settings_and_compares_both_on_the_host(ship_world):
    world = ship_world
    keys, parameters = _expect_shipping(world)
    assert world.tool("ship", "--rev", REV, "--apply") == 0
    world.cloud.all_used()
    archive_sha = hashlib.sha256(b"zip of the commit").hexdigest()
    env_sha = hashlib.sha256((world.home / "solace-release" / f"{REV}-staging.env").read_bytes()).hexdigest()
    assert [key.value for key in keys] == [f"artifacts/{REV}.zip", f"artifacts/{REV}-{env_sha}.env"]
    script = "\n".join(parameters.value["commands"])
    assert f"{archive_sha}  /tmp/{REV}.zip" in script and f"{env_sha}  /tmp/{REV}-{env_sha}.env" in script
    # the command history of SSM keeps the parameters: no address, no name of a mailbox
    assert "@" not in script and "relay" not in script
    archive = next(argv for argv, _ in world.ran if "archive" in argv)
    assert "core.autocrlf=false" in archive and archive[-1] == REV
    assert "unlock" in world.text and "session" in world.text and "GOOGLE_OAUTH_CLIENT_ID" in world.text


@pytest.mark.parametrize(("change_world", "said"), [
    ({"check_code": 1}, "X-07"), ({"committed": "c" * 40}, "is not the one"), ({"kind": b"tree\n"}, "commit"),
])
def test_ship_stops_before_aws_when_the_secrets_or_the_commit_are_not_right(ship_world, change_world, said):
    for name, value in change_world.items():
        setattr(ship_world, name, value)
    assert ship_world.tool("ship", "--rev", REV, "--apply") == 3
    assert said in ship_world.text and ship_world.cloud.profiles == []


def test_a_login_of_the_alert_relay_without_its_password_is_not_shipped(ship_world):
    """The first start would fail on the host, after the build: Alertmanager does not start without it."""
    (ship_world.root / "deploy/secrets/staging.sops.yaml").write_text("OTHER: ENC[x]\n", encoding="utf-8")
    assert ship_world.tool("ship", "--rev", REV) == 3
    assert "ALERTMANAGER_SMTP_PASSWORD" in ship_world.text and "alert_relay_user" in ship_world.text and "Nothing was sent" in ship_world.text
    assert ship_world.cloud.profiles == []
    ship_world.settings(alert_relay_user="")
    assert ship_world.tool("ship", "--rev", REV) == 0


@pytest.mark.parametrize("rev", ["main", REV[:7], f"{REV};id"])
def test_ship_takes_a_full_commit_id_only(ship_world, rev):
    assert ship_world.tool("ship", "--rev", rev, "--apply") == 3
    assert "40" in ship_world.text and ship_world.ran == []


def test_ship_stops_when_the_host_is_of_another_environment(ship_world):
    ship_world.cloud.signed_in("deployer")
    expect_host(ship_world, environment="production")
    assert ship_world.tool("ship", "--rev", REV, "--apply") == 3
    assert "production" in ship_world.text
    ship_world.cloud.all_used()


def test_ship_sends_nothing_to_a_host_that_does_not_answer(ship_world):
    ship_world.cloud.signed_in("deployer")
    expect_host(ship_world)
    ship_world.cloud.on("deployer", "ssm").add_response("describe_instance_information", {"InstanceInformationList": []})
    assert ship_world.tool("ship", "--rev", REV, "--apply") == 3
    assert "does not answer" in ship_world.text and "status" in ship_world.text
    ship_world.cloud.all_used()


def test_ship_says_when_the_host_refused(ship_world):
    _expect_shipping(ship_world, status="Failed", output="FAILED for owner@example.com")
    assert ship_world.tool("ship", "--rev", REV, "--apply") == 1
    assert "Failed" in ship_world.text and "owner@" not in ship_world.text and "unlock" not in ship_world.text


@pytest.mark.skipif(os.name != "posix", reason="the script runs on the Linux host")
@pytest.mark.parametrize("broken", ["", "archive", "settings", "host"])
def test_the_host_script_replaces_all_or_nothing(tmp_path, broken):
    from deploy.aws import ship

    store, box = tmp_path / "bucket", tmp_path / "host"
    for folder in (store, box / "opt/solace", box / "etc/solace", box / "tmp", tmp_path / "bin"):
        folder.mkdir(parents=True)
    (box / "opt/solace-staging-ready").touch()
    (box / "opt/solace/release").write_text("old", encoding="utf-8")
    (box / "etc/solace/staging.env").write_text("DOMAIN=old.example.com\n# note\nGOOGLE_OAUTH_CLIENT_ID=mine\n", encoding="utf-8")
    archive, text = store / f"{REV}.zip", "ENVIRONMENT=staging\nDOMAIN=app.example.com\n"
    import zipfile
    with zipfile.ZipFile(archive, "w") as packed:
        packed.writestr("release", "new")
    sums = [hashlib.sha256(archive.read_bytes()).hexdigest(), hashlib.sha256(text.encode()).hexdigest()]
    (store / f"{REV}-{sums[1]}.env").write_text(text, encoding="utf-8")
    if broken == "host":                # its first start is not finished
        (box / "opt/solace-staging-ready").unlink()
    elif broken:
        with next(p for p in store.iterdir() if p.suffix == {"archive": ".zip", "settings": ".env"}[broken]).open("ab") as handle:
            handle.write(b"tampered")
    # `aws s3 cp s3://bucket/artifacts/NAME TARGET ...`, and an unzip for machines without one
    (tmp_path / "bin/aws").write_text(f'#!/bin/sh\ncp "{store}/$(basename "$3")" "$4"\n', encoding="utf-8")
    (tmp_path / "bin/unzip").write_text('#!/bin/sh\nexec python3 -m zipfile -e "$2" "$4"\n', encoding="utf-8")
    for name in ("aws", "unzip"):
        (tmp_path / "bin" / name).chmod(0o755)
    script = "\n".join(ship.host_script(REV, BUCKET, *sums, "staging"))
    script = re.sub(r"(?<![\w.])/(opt|etc|tmp)/", rf"{box}/\1/", script)
    run = subprocess.run(["sh", "-c", script], capture_output=True, text=True, env={"PATH": f"{tmp_path / 'bin'}:{os.environ['PATH']}"})
    env_file = box / "etc/solace/staging.env"
    if broken:
        assert run.returncode != 0
        assert ("not ready" in run.stderr) == (broken == "host")
        assert (box / "opt/solace/release").read_text(encoding="utf-8") == "old" and "old.example.com" in env_file.read_text(encoding="utf-8")
        return
    assert run.returncode == 0, run.stderr
    assert (box / "opt/solace/release").read_text(encoding="utf-8") == "new"
    assert (box / "opt/solace.old/release").read_text(encoding="utf-8") == "old"
    assert env_file.read_text(encoding="utf-8") == f"{text}GOOGLE_OAUTH_CLIENT_ID=mine\n"     # a line of the operator stays
    assert env_file.stat().st_mode & 0o777 == 0o600
    assert "GOOGLE_OAUTH_CLIENT_ID" in run.stdout and "mine" not in run.stdout and "example.com" not in run.stdout
    assert list((box / "tmp").iterdir()) == []


# --------------------------------------------------------------------------- names


def test_no_name_or_text_for_aws_has_an_em_dash(world):
    for path in (REPO / "deploy" / "aws").glob("*.py"):
        assert path.read_text(encoding="utf-8").isascii(), path.name
