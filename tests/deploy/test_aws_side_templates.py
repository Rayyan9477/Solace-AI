"""WS-03.F8: every AWS object of the owner's way is in a file, and the grants fit what DEPLOY.md tells the owner to do.

The policies are checked with the offline evaluator: the table of DEPLOY.md 0.2, every command that uses the deployer's
profile, every resource type of the host template, and what the host and the mail user may do. Nothing here calls AWS.
"""
import json
import re
import subprocess
import sys

import pytest
import yaml

from scripts.ci import iac_lint
from tests.deploy.aws_policy_eval import decide
from tests.deploy.conftest import REPO, _CfnLoader

AWS_DIR = REPO / "infrastructure/aws-staging"
DEPLOY = (AWS_DIR / "DEPLOY.md").read_text(encoding="utf-8")
ACCOUNT = "253025918446"
TEMPLATES = ("solace-staging.yaml", "solace-mail.yaml", "solace-staging-watch.yaml")
DEPLOYER = ("solace-staging-deployer-policy.json", "solace-staging-roles-policy.json", "solace-staging-deployer-host-policy.json")
BOUNDARY = "solace-staging-boundary.json"
EC2 = f"arn:aws:ec2:us-east-1:{ACCOUNT}:"
USER = f"arn:aws:iam::{ACCOUNT}:user/MedCodex-Local"
ROLE, PROFILE = f"arn:aws:iam::{ACCOUNT}:role/solace-staging-role", f"arn:aws:iam::{ACCOUNT}:instance-profile/solace-staging-instance-profile"
ARTIFACTS, BACKUPS = "arn:aws:s3:::solace-staging-artifactbucket-abc", "arn:aws:s3:::solace-staging-backupbucket-abc"
KEY = f"arn:aws:kms:us-east-1:{ACCOUNT}:key/k-1"
TOPIC = f"arn:aws:sns:us-east-1:{ACCOUNT}:solace-staging-AlarmTopic-abc"
WATCH_ALARMS = ["solace-staging-watch-alert-path", "solace-staging-watch-mail-relay", "solace-staging-watch-edge"]
ZONE = "arn:aws:route53:::hostedzone/HOSTEDZONEIDNOTSET"          # the owner puts the id of the zone in its place
MADE = {"aws:RequestTag/Project": "solace-staging"}               # what CloudFormation asks for with the tags of the template
OURS = {"aws:ResourceTag/Project": "solace-staging"}
HOST = {"ec2:SourceInstanceARN": f"{EC2}instance/i-1"}            # a request that comes from the instance


def _json(name):
    return json.loads((AWS_DIR / name).read_text(encoding="utf-8"))


def _deployer(action, resource="*", context=None):
    return decide([_json(name) for name in DEPLOYER], action, resource, context)


def _template(name):
    return yaml.load((AWS_DIR / name).read_text(encoding="utf-8"), Loader=_CfnLoader)  # noqa: S506  a SafeLoader subclass


def _of_type(template, kind):
    return {n: r["Properties"] for n, r in template["Resources"].items() if r["Type"] == kind}


def _section(start, end="\n## "):
    return DEPLOY.split(f"\n{start}", 1)[1].split(end, 1)[0]


def _blocks(kind="bash", text=DEPLOY):
    return [re.sub(r"\\\n\s*", " ", b) for _, b in re.findall(rf"^( *)```{kind}\n(.*?)^\1```$", text, re.M | re.S)]


# --- the policies are files --------------------------------------------------------------------------

def test_the_runbook_holds_no_policy_and_names_the_four_files():
    assert '"Statement"' not in DEPLOY and not re.search(r"<<'?JSON", DEPLOY)
    grant = _section("### 0.1", "\n### ")
    for name in (*DEPLOYER, BOUNDARY):
        assert name in grant and set(_json(name)) == {"Version", "Statement"}
    # IAM counts a managed policy without its white space, and refuses more than 6,144 characters
    sizes = {n: len(json.dumps(_json(n), separators=(",", ":"))) for n in (*DEPLOYER, BOUNDARY)}
    assert [n for n, size in sizes.items() if size > 6144] == []


def test_no_command_hands_the_aws_cli_a_path_of_the_shell():
    # Git Bash has a /tmp of its own; the aws program of Windows looks for another one
    given = re.findall(r"file://(\S+)", DEPLOY)
    assert given and [p for p in given if "/" in p or "$" in p] == []
    missing = [p for p in given if not (AWS_DIR / p).exists()]
    assert missing == ["host-policy-with-zone.json"]      # made by the step itself, in this folder, and removed at its end
    assert "rm host-policy-with-zone.json" in _section("### 0.1", "\n### ")


def test_every_policy_and_stack_is_made_from_its_own_file():
    # the boundary made from the roles policy would cut the host off from everything
    grant = [line for block in _blocks(text=_section("### 0.1", "\n### ")) for line in block.splitlines()]
    made = [re.search(r"--policy-name (\S+)\s+--policy-document file://(\S+)", line).groups() for line in grant if "aws iam create-policy" in line]
    assert made == [("solace-staging-boundary", BOUNDARY), ("SolaceStagingRolesForMedCodexLocal", "solace-staging-roles-policy.json"),
                    ("SolaceStagingDeployerForMedCodexLocal", "solace-staging-deployer-policy.json"),
                    ("SolaceStagingHostForMedCodexLocal", "host-policy-with-zone.json")]
    (zone,) = (line for line in grant if ">host-policy-with-zone.json" in line)
    assert re.search(r"(\S+) >host-policy-with-zone\.json$", zone)[1] == "solace-staging-deployer-host-policy.json"
    stacks = re.findall(r"aws cloudformation create-(?:stack|change-set) .*?--stack-name (\S+) .*?--template-body file://(\S+)", "\n".join(_blocks()))
    assert sorted(stacks) == sorted([("solace-staging", TEMPLATES[0])] * 2 + [("solace-mail", TEMPLATES[1]), ("solace-staging-watch", TEMPLATES[2])])


@pytest.mark.parametrize("name", [*TEMPLATES, *DEPLOYER, BOUNDARY])
def test_only_ascii_and_no_access_key(name):
    text = (AWS_DIR / name).read_text(encoding="utf-8")
    assert text.isascii()                                  # AWS refuses a dash of a word processor in many descriptions
    assert "AWS::IAM::AccessKey" not in text and not re.search(r"\bAKIA[A-Z0-9]{16}\b", text)


def test_the_lint_reads_every_template_and_finds_nothing():
    assert tuple(iac_lint.TEMPLATES) == tuple(f"infrastructure/aws-staging/{n}" for n in TEMPLATES)
    lint, guard = iac_lint.commands(REPO, python=sys.executable)
    done = subprocess.run(lint, capture_output=True, text=True, timeout=300, check=False)  # noqa: S603
    assert done.returncode == 0, done.stdout + done.stderr
    assert guard[guard.index("-d") + 1].endswith("solace-staging.yaml")


def test_no_template_takes_or_shows_a_secret():
    for name in TEMPLATES:
        template = _template(name)
        names = [*template["Parameters"], *template["Outputs"]]
        assert [n for n in names if re.search(r"password|secret|token|accesskey|credential", n, re.I)] == [], name


# --- the grant of the deployer -----------------------------------------------------------------------

def _documented_checks():
    """What the shell block of DEPLOY.md 0.2 asks AWS, run with a recorder in place of ``aws``: (expected, action, arn, context)."""
    (block,) = (b for b in re.findall(r"^```bash\n(.*?)^```$", _section("### 0.2", "\n### "), re.M | re.S) if "check()" in b)
    head, *groups = re.split(r"^# expected: (\w+)$", block, flags=re.M)
    found = []
    for expected, calls in zip(groups[::2], groups[1::2], strict=True):
        script = 'aws() { printf "%s\\n" "$@" end-of-call; }\n' + head + calls
        out = subprocess.run(["bash", "-euc", script], capture_output=True, text=True, timeout=60, check=True).stdout  # noqa: S603, S607
        for call in out.split("end-of-call\n"):
            args = call.splitlines()
            if "simulate-principal-policy" not in args:
                continue
            assert args[args.index("--policy-source-arn") + 1] == USER
            actions = args[args.index("--action-names") + 1:args.index("--resource-arns")]
            context = {}
            if "--context-entries" in args:
                name, value, kind = re.fullmatch(r"ContextKeyName=(.+),ContextKeyValues=(.+),ContextKeyType=(.+)",
                                                 args[args.index("--context-entries") + 1]).groups()
                assert kind == "string"
                context = {name: value}
            found += [(expected, a, args[args.index("--resource-arns") + 1], context) for a in actions]
    return found


def test_the_table_of_the_runbook_says_what_the_policies_do():
    checks = _documented_checks()
    assert len(checks) >= 40 and {c[0] for c in checks} == {"allowed", "implicitDeny", "explicitDeny"}
    wrong = [(action, arn, expected) for expected, action, arn, context in checks if _deployer(action, arn, context) != expected]
    assert wrong == []


def test_check_grant_asks_what_the_table_of_the_runbook_asks():
    from deploy.aws import stacks

    tool = [(row.expected, action, row.resource, dict(row.context)) for row in stacks.GRANT_TABLE for action in row.actions]
    documented = _documented_checks()
    assert [row for row in documented if row not in tool] == [row for row in tool if row not in documented] == []
    watch = f"arn:aws:cloudformation:us-east-1:{ACCOUNT}:stack/solace-staging-watch/check"
    assert {(expected, action) for expected, action, arn, _ in tool if arn == watch} == {
        ("allowed", "cloudformation:DescribeStacks"), ("implicitDeny", "cloudformation:DeleteStack"), ("implicitDeny", "cloudformation:CreateChangeSet")}


def test_the_deployer_may_simulate_only_its_own_grant():
    # the preflight of the release gate and the table of 0.2 need it
    assert _deployer("iam:SimulatePrincipalPolicy", USER) == "allowed"
    for other in (f"arn:aws:iam::{ACCOUNT}:user/another", ROLE, "*"):
        assert _deployer("iam:SimulatePrincipalPolicy", other) == "implicitDeny"
    asked = {(c[0], c[2]) for c in _documented_checks() if c[1] == "iam:SimulatePrincipalPolicy"}
    assert asked == {("allowed", USER), ("implicitDeny", f"arn:aws:iam::{ACCOUNT}:user/another")}


STACK = f"arn:aws:cloudformation:us-east-1:{ACCOUNT}:stack/solace-staging/1"
# every call of the deployer's profile that the runbook documents: what IAM is asked for it
COMMANDS = {
    "sts get-caller-identity": [],                          # needs no right
    "iam simulate-principal-policy": [("iam:SimulatePrincipalPolicy", USER, {})],
    "cloudformation describe-stacks": [("cloudformation:DescribeStacks", STACK, {})],
    "cloudformation describe-stack-resource": [("cloudformation:DescribeStackResource", STACK, {})],
    "cloudformation create-stack": [("cloudformation:CreateStack", STACK, {}), ("cloudformation:TagResource", STACK, {}),
                                    ("ssm:GetParameters", "arn:aws:ssm:us-east-1::parameter/aws/service/ami-amazon-linux-latest/x", {})],
    "cloudformation create-change-set": [("cloudformation:CreateChangeSet", STACK, {})],
    "cloudformation describe-change-set": [("cloudformation:DescribeChangeSet", STACK, {})],
    "cloudformation execute-change-set": [("cloudformation:ExecuteChangeSet", STACK, {})],
    "cloudformation delete-stack": [("cloudformation:DeleteStack", STACK, {})],
    "cloudformation wait": [("cloudformation:DescribeStacks", STACK, {}), ("cloudformation:DescribeChangeSet", STACK, {})],
    "ec2 describe-instances": [("ec2:DescribeInstances", "*", {})],
    "ec2 wait": [("ec2:DescribeInstances", "*", {})],
    "ec2 stop-instances": [("ec2:StopInstances", f"{EC2}instance/i-1", OURS)],
    "ec2 detach-volume": [("ec2:DetachVolume", f"{EC2}{r}", OURS) for r in ("instance/i-1", "volume/vol-1")],
    "bedrock list-foundation-models": [("bedrock:ListFoundationModels", "*", {})],
    "bedrock list-inference-profiles": [("bedrock:ListInferenceProfiles", "*", {})],
    "bedrock get-inference-profile": [("bedrock:GetInferenceProfile", "*", {})],
    "sns list-subscriptions-by-topic": [("sns:ListSubscriptionsByTopic", TOPIC, {})],
    "cloudwatch describe-alarms": [("cloudwatch:DescribeAlarms", "*", {})],
    "ssm start-session": [("ssm:StartSession", f"{EC2}instance/i-1", {"ssm:resourceTag/Project": "solace-staging"}),
                          ("ssm:StartSession", f"arn:aws:ssm:us-east-1:{ACCOUNT}:document/SSM-SessionManagerRunShell", {}),
                          ("ssm:TerminateSession", f"arn:aws:ssm:us-east-1:{ACCOUNT}:session/MedCodex-Local-1", {"aws:username": "MedCodex-Local"})],
    "ssm get-document": [("ssm:GetDocument", f"arn:aws:ssm:us-east-1:{ACCOUNT}:document/SSM-SessionManagerRunShell", {})],
    "s3 cp": [("s3:PutObject", f"{ARTIFACTS}/artifacts/1.zip", {"aws:ResourceAccount": ACCOUNT})],
}


def test_the_deployer_may_do_everything_that_the_runbook_does_with_its_profile():
    calls = [line for block in (*_blocks(), *_blocks("powershell")) for line in block.splitlines()]
    inline = re.findall(r"`(aws [^`]+)`", " ".join(DEPLOY.split()))
    used = {" ".join(m) for line in (*calls, *inline) if '--profile "$PROFILE"' in line
            for m in re.findall(r"\baws ([a-z0-9]+) ([a-z-]+)", line)}
    assert used == set(COMMANDS)
    assert [(c, *w[:2]) for c, wants in COMMANDS.items() for w in wants if _deployer(*w) != "allowed"] == []


def test_the_deployer_may_run_the_release_gate():
    host = {"ssm:resourceTag/Project": "solace-staging"}
    ours = {"aws:ResourceAccount": ACCOUNT}
    for action, arn, context in (
            ("ssm:DescribeInstanceInformation", "*", {}), ("ssm:GetCommandInvocation", "*", {}),
            ("ssm:SendCommand", f"{EC2}instance/i-1", host), ("ssm:SendCommand", "arn:aws:ssm:us-east-1::document/AWS-RunShellScript", {}),
            ("ssm:SendCommand", ARTIFACTS, {}), ("s3:PutObject", f"{ARTIFACTS}/artifacts/1.zip", ours),
            ("s3:GetObject", f"{ARTIFACTS}/gate/1/results/summary.json", ours), ("s3:ListBucket", ARTIFACTS, {})):
        assert _deployer(action, arn, context) == "allowed", action
    assert _deployer("ssm:SendCommand", f"{EC2}instance/i-other") == "implicitDeny"


def _each(actions, *arns, **context):
    return [(a, arn, context.get("when", {})) for a in actions.split() for arn in arns]


ALARM = f"arn:aws:cloudwatch:us-east-1:{ACCOUNT}:alarm:solace-staging-CpuAlarm-abc"
BOUND = {"iam:PermissionsBoundary": f"arn:aws:iam::{ACCOUNT}:policy/solace-staging-boundary"}
_BUCKET = ("s3:CreateBucket s3:PutBucketTagging s3:PutEncryptionConfiguration s3:PutBucketVersioning s3:PutBucketPublicAccessBlock"
           " s3:PutLifecycleConfiguration")
# what CloudFormation does with the deployer's rights for each type of resource in solace-staging.yaml, at a creation and a removal
RESOURCES = {
    "AWS::IAM::Role": [*_each("iam:CreateRole", ROLE, when=BOUND), *_each("iam:TagRole iam:GetRole iam:DeleteRole iam:DetachRolePolicy", ROLE),
                       *_each("iam:AttachRolePolicy", ROLE, when=BOUND | {
                           "iam:PolicyARN": "arn:aws:iam::aws:policy/AmazonSSMManagedInstanceCore"})],
    "AWS::IAM::RolePolicy": [*_each("iam:PutRolePolicy", ROLE, when=BOUND), *_each("iam:GetRolePolicy iam:DeleteRolePolicy", ROLE)],
    "AWS::IAM::InstanceProfile": [*_each("iam:CreateInstanceProfile iam:GetInstanceProfile iam:AddRoleToInstanceProfile"
                                         " iam:RemoveRoleFromInstanceProfile iam:DeleteInstanceProfile", PROFILE),
                                  *_each("iam:PassRole", ROLE, when={"iam:PassedToService": "ec2.amazonaws.com"})],
    "AWS::S3::Bucket": [*_each(_BUCKET, ARTIFACTS, BACKUPS), *_each("s3:PutBucketObjectLockConfiguration", BACKUPS)],
    "AWS::S3::BucketPolicy": _each("s3:PutBucketPolicy s3:GetBucketPolicy", ARTIFACTS, BACKUPS),
    "AWS::KMS::Key": [*_each("kms:CreateKey kms:TagResource", "*", when=MADE),
                      *_each("kms:EnableKeyRotation kms:DescribeKey kms:GetKeyPolicy kms:GetKeyRotationStatus kms:ListResourceTags", KEY, when=OURS)],
    "AWS::EC2::SecurityGroup": [*_each("ec2:CreateSecurityGroup", f"{EC2}security-group/*", when=MADE), *_each("ec2:CreateSecurityGroup", f"{EC2}vpc/vpc-1"),
                                *_each("ec2:CreateTags", f"{EC2}security-group/sg-1", when=MADE | {"ec2:CreateAction": "CreateSecurityGroup"}),
                                *_each("ec2:AuthorizeSecurityGroupIngress ec2:RevokeSecurityGroupIngress ec2:AuthorizeSecurityGroupEgress"
                                       " ec2:RevokeSecurityGroupEgress ec2:DeleteSecurityGroup", f"{EC2}security-group/sg-1", when=OURS)],
    "AWS::EC2::Instance": [*_each("ec2:RunInstances", f"{EC2}instance/*", f"{EC2}volume/*", when=MADE),
                           *_each("ec2:RunInstances", f"{EC2}subnet/s-1", f"{EC2}network-interface/*"),
                           *_each("ec2:RunInstances", "arn:aws:ec2:us-east-1::image/ami-1", when={"ec2:Owner": "amazon"}),
                           *_each("ec2:RunInstances", f"{EC2}security-group/sg-1", when=OURS),
                           *_each("ec2:CreateTags", f"{EC2}instance/i-1", f"{EC2}volume/vol-1", when=MADE | {"ec2:CreateAction": "RunInstances"}),
                           *_each("ec2:TerminateInstances ec2:StopInstances ec2:StartInstances", f"{EC2}instance/i-1", when=OURS)],
    "AWS::EC2::EIP": [*_each("ec2:AllocateAddress", f"{EC2}elastic-ip/*", when=MADE),
                      *_each("ec2:CreateTags", f"{EC2}elastic-ip/eipalloc-1", when=MADE | {"ec2:CreateAction": "AllocateAddress"}),
                      *_each("ec2:ReleaseAddress", f"{EC2}elastic-ip/eipalloc-1", when=OURS)],
    "AWS::EC2::EIPAssociation": [*_each("ec2:AssociateAddress", f"{EC2}elastic-ip/eipalloc-1", f"{EC2}instance/i-1", when=OURS),
                                 *_each("ec2:DisassociateAddress", f"{EC2}elastic-ip/eipalloc-1", when=OURS),
                                 *_each("ec2:DisassociateAddress", f"{EC2}network-interface/eni-1")],
    "AWS::Route53::RecordSet": [*_each("route53:ChangeResourceRecordSets", ZONE, when={"route53:ChangeResourceRecordSetsRecordTypes": ["A"]}),
                                *_each("route53:GetHostedZone route53:ListResourceRecordSets", ZONE),
                                *_each("route53:GetChange", "arn:aws:route53:::change/C1")],
    "AWS::EC2::Volume": [*_each("ec2:CreateVolume", f"{EC2}volume/*", when=MADE),
                         *_each("ec2:CreateTags", f"{EC2}volume/vol-1", when=MADE | {"ec2:CreateAction": "CreateVolume"}),
                         *_each("ec2:ModifyVolume ec2:CreateSnapshot ec2:DeleteVolume", f"{EC2}volume/vol-1", when=OURS),
                         *_each("ec2:CreateSnapshot", "arn:aws:ec2:us-east-1::snapshot/*")],
    "AWS::EC2::VolumeAttachment": _each("ec2:AttachVolume ec2:DetachVolume", f"{EC2}volume/vol-1", f"{EC2}instance/i-1", when=OURS),
    "AWS::SNS::Topic": [*_each("sns:CreateTopic sns:TagResource sns:GetTopicAttributes sns:DeleteTopic sns:Unsubscribe", TOPIC),
                        *_each("sns:Subscribe", TOPIC, when={"sns:Protocol": "email"})],
    "AWS::CloudWatch::Alarm": [*(("cloudwatch:PutMetricAlarm", ALARM, {"cloudwatch:AlarmActions": [TOPIC, *more]}) for more in (
                                   [], ["arn:aws:automate:us-east-1:ec2:recover"], ["arn:aws:automate:us-east-1:ec2:reboot"])),
                               *_each("cloudwatch:DeleteAlarms", ALARM)],
}


def test_the_deployer_may_make_and_remove_every_resource_of_the_host_stack():
    template = _template("solace-staging.yaml")
    assert set(RESOURCES) == {r["Type"] for r in template["Resources"].values()}      # a new type needs a line above
    assert [(kind, *w[:2]) for kind, wants in RESOURCES.items() for w in wants if _deployer(*w) != "allowed"] == []
    # each A record of the template, and no other kind: with a CNAME the keys could hand a name to somebody else
    assert _deployer("route53:ChangeResourceRecordSets", ZONE, {"route53:ChangeResourceRecordSetsRecordTypes": ["A", "CNAME"]}) == "implicitDeny"
    # the same things of another project
    others = [w for wants in RESOURCES.values() for w in wants if w[2] in (OURS, MADE)]
    assert len(others) > 20 and [w[:2] for w in others if _deployer(w[0], w[1], {k: "other" for k in w[2]}) == "allowed"] == []


def test_the_owner_makes_what_the_deployer_may_not():
    """The mail stack, the grant and the watcher run with the admin profile: the keys of the deployer get no right for them."""
    for name in ("solace-mail", "solace-grant"):
        assert _deployer("cloudformation:CreateStack", f"arn:aws:cloudformation:us-east-1:{ACCOUNT}:stack/{name}/1") == "implicitDeny"
    sender = f"arn:aws:iam::{ACCOUNT}:user/solace-staging-mail-sender"
    for action in ("iam:CreateUser", "iam:PutUserPolicy", "iam:CreateAccessKey"):
        assert _deployer(action, sender) == "implicitDeny"
    # the handler of AWS::Budgets::Budget needs the tag rights too, and the commands of 3.1 have rights of their own
    budget = f"arn:aws:budgets::{ACCOUNT}:budget/solace-staging-watch-monthly"
    for action, arn in (("budgets:ListTagsForResource", budget), ("budgets:TagResource", budget),
                        *((a, ALARM) for a in ("cloudwatch:DisableAlarmActions", "cloudwatch:EnableAlarmActions"))):
        assert _deployer(action, arn) == "implicitDeny", action
    for name in ("solace-mail", "solace-staging-watch"):
        (made,) = (line for b in _blocks() for line in b.splitlines() if re.search(rf"create-stack .*--stack-name {name} ", line))
        assert '--profile "$ADMIN"' in made and f"file://{name}.yaml" in made
    # but PutMetricAlarm can switch the mails of an alarm off as well, so a check after a leak has to look at the watcher
    watcher = f"arn:aws:cloudwatch:us-east-1:{ACCOUNT}:alarm:{WATCH_ALARMS[0]}"
    assert _deployer("cloudwatch:PutMetricAlarm", watcher, {"cloudwatch:AlarmActions": [TOPIC]}) == "allowed"
    assert "those of the watcher included" in " ".join(_section("### 0.1", "\n### ").split())
    (look,) = (line for b in _blocks(text=_section("## 8.")) for line in b.splitlines() if "describe-alarms" in line)
    assert "ActionsEnabled" in look and "`solace-staging-watch-*` alarms" in _section("## 8.")


def test_the_runbook_names_what_the_deployer_can_still_break_in_the_stacks_of_the_owner():
    """Those stacks run with the admin profile, but the policy still reaches some of what they make. As long as it does, the owner reads
    it before the grant and looks at it after a leak; when the policy loses the right, the sentence goes too."""
    grant, leak = " ".join(_section("### 0.1", "\n### ").split()), _section("## 8.").split("To revoke the deployer grant", 1)[1]
    looks = [line for b in _blocks(text=leak) for line in b.splitlines()]
    identity, budget = f"arn:aws:ses:us-east-1:{ACCOUNT}:identity/example.com", f"arn:aws:budgets::{ACCOUNT}:budget/solace-staging-watch-monthly"
    for actions, arn, says, command in (
            (("ses:DeleteEmailIdentity",), identity, "delete the SES identity of the domain", "aws sesv2 get-email-identity"),
            (("budgets:ModifyBudget", "budgets:DeleteBudget"), budget, "change or delete the budget", "aws budgets describe-budgets")):
        may = "allowed" in {_deployer(a, arn) for a in actions}
        assert may == (says in grant), says
        assert not may or [line for line in looks if command in line and '--profile "$ADMIN"' in line], command
    expected = " ".join(leak.split("aws budgets describe-budgets", 1)[1].split())
    # the relay still accepts the login, so the watcher stays green
    assert ("the watcher does not notice" in grant) == (_deployer("ses:DeleteEmailIdentity", identity) == "allowed")
    assert "`True` and `SUCCESS`" in expected and "`solace-staging-watch-monthly`" in expected


# --- what the host may do ---------------------------------------------------------------------------

MODEL = "arn:aws:bedrock:us-east-1::foundation-model/vendor.synthetic-v1:0"


def _resolved(value):
    """A template value with the names that AWS would fill in."""
    names = {"ArtifactBucket.Arn": ARTIFACTS, "BackupBucket.Arn": BACKUPS, "BackupKmsKey.Arn": KEY, "BedrockInvokeResourceArns": [MODEL],
             "AWS::Partition": "aws", "AWS::Region": "us-east-1", "AWS::AccountId": ACCOUNT, "SenderAddress": "alerts@example.com"}
    if isinstance(value, list):
        return [_resolved(v) for v in value]
    if not isinstance(value, dict):
        return value
    if set(value) <= {"Ref", "Fn::GetAtt"}:
        return names[next(iter(value.values()))]
    if set(value) == {"Fn::Sub"}:
        return re.sub(r"\$\{([^}]+)\}", lambda m: names[m[1]], value["Fn::Sub"])
    return {k: _resolved(v) for k, v in value.items()}


def _host_policies():
    return [_resolved(p["PolicyDocument"]) for p in _of_type(_template("solace-staging.yaml"), "AWS::IAM::RolePolicy").values()]


HOST_MAY = [
    ("s3:GetObject", f"{ARTIFACTS}/artifacts/1.zip", {"aws:ResourceAccount": ACCOUNT}),
    ("s3:PutObject", f"{ARTIFACTS}/gate/1/results/summary.json", {"aws:ResourceAccount": ACCOUNT}),
    ("s3:PutObject", f"{BACKUPS}/postgres/wal/1.gpg", {"aws:ResourceAccount": ACCOUNT}),
    ("s3:GetObject", f"{BACKUPS}/postgres/wal/1.gpg", {"aws:ResourceAccount": ACCOUNT}),
    ("s3:ListBucket", BACKUPS, {"aws:ResourceAccount": ACCOUNT}),
    ("kms:GenerateDataKey", KEY, {"kms:ViaService": "s3.us-east-1.amazonaws.com"}),
    ("bedrock:InvokeModel", MODEL, {}),
    ("cloudwatch:PutMetricData", "*", {"cloudwatch:namespace": "SolaceStaging"}),   # memory, disks and the heartbeat of the watcher
]


@pytest.mark.parametrize("action,arn,context", HOST_MAY, ids=lambda v: v if isinstance(v, str) and ":" in v and "arn" not in v else "")
def test_the_host_may_do_its_work_within_the_boundary(action, arn, context):
    assert decide(_host_policies(), action, arn, context | HOST, boundary=_json(BOUNDARY)) == "allowed"


def test_every_call_that_our_commands_make_on_the_host_is_within_the_boundary():
    """The scripts that the tool and the gate send, and those of deploy/host: they run with the role of the instance."""
    from deploy.aws import ship
    from scripts.test import release_gate

    rev, sha = "0" * 40, "a" * 64
    sent = [*ship.host_script(rev, "solace-staging-artifactbucket-abc", sha, sha, "staging"),
            *release_gate.host_commands(rev, "solace-staging-artifactbucket-abc", sha256=sha, attempt="b" * 32)]
    files = [(REPO / "deploy/host" / name).read_text(encoding="utf-8") for name in ("solace-host.sh", "heartbeat.py")]
    text = "\n".join([*sent, *files, (REPO / "scripts/test/release_gate.py").read_text(encoding="utf-8").split("def run(", 1)[1]])
    text = re.sub(r"--region \S+ ", "", re.sub(r'",\s*"', " ", text))
    ours, instance = {"aws:ResourceAccount": ACCOUNT}, {"cloudwatch:namespace": "SolaceStaging"}
    calls = {
        "s3 cp s3://": [("s3:GetObject", f"{ARTIFACTS}/artifacts/{rev}.zip", ours)],
        "s3 cp --recursive": [("s3:PutObject", f"{ARTIFACTS}/gate/{rev}/results/{'b' * 32}/run1/x.xml", ours)],
        "s3 ls": [("s3:ListBucket", BACKUPS, ours)],
        "s3 sync": [("s3:ListBucket", BACKUPS, ours), ("s3:GetObject", f"{BACKUPS}/postgres/base/1", ours),
                    ("kms:Decrypt", KEY, {"kms:ViaService": "s3.us-east-1.amazonaws.com"})],
        "cloudwatch put-metric-data": [("cloudwatch:PutMetricData", "*", instance)],
    }
    made = set(re.findall(r"\baws ((?:s3 cp (?:--recursive|s3://))|s3 (?!cp)[a-z]+|(?!s3 )[a-z0-9]+ [a-z]+-[a-z-]+)", text))
    assert made == set(calls)
    # and the SSM agent, which puts the output of the gate into the bucket
    more = [(action, f"{ARTIFACTS}/gate/{rev}/ssm-output/1/stdout", ours) for action in ("s3:PutObject", "s3:PutObjectAcl")]
    assert [(action, arn) for action, arn, context in (*more, *(w for wants in calls.values() for w in wants))
            if decide(_host_policies(), action, arn, context | HOST, boundary=_json(BOUNDARY)) != "allowed"] == []


@pytest.mark.parametrize("action,arn,context,answer", [
    ("s3:DeleteObject", f"{BACKUPS}/postgres/wal/1.gpg", {}, "explicitDeny"),
    ("s3:PutObject", f"{ARTIFACTS}/artifacts/1.zip", {"aws:ResourceAccount": ACCOUNT}, "implicitDeny"),    # the code that it runs
    ("ssm:GetParameter", f"arn:aws:ssm:us-east-1:{ACCOUNT}:parameter/x", {}, "explicitDeny"),
    ("cloudwatch:PutMetricData", "*", {"cloudwatch:namespace": "AWS/EC2"}, "implicitDeny"),
    ("cloudwatch:DisableAlarmActions", ALARM, {}, "implicitDeny"),          # a host in the wrong hands cannot silence its watcher
    ("ses:SendRawEmail", f"arn:aws:ses:us-east-1:{ACCOUNT}:identity/example.com", {}, "implicitDeny"),
    ("iam:CreateAccessKey", USER, {}, "implicitDeny")])
def test_the_host_may_not(action, arn, context, answer):
    assert decide(_host_policies(), action, arn, context | HOST, boundary=_json(BOUNDARY)) == answer


# --- the edge ---------------------------------------------------------------------------------------

def test_every_site_of_the_edge_has_a_record_and_every_record_a_site():
    # without its record Caddy asks for a certificate again and again, and never gets one
    caddy = (REPO / "Caddyfile").read_text(encoding="utf-8")
    strict = (REPO / "docker-compose.prod.yml").read_text(encoding="utf-8")
    sites = set()
    for site in re.findall(r"^([\w.-]*\{\$[A-Z_]+\}) \{$", caddy, re.M):
        name = re.search(r"\{\$([A-Z_]+)\}", site)[1]
        if name != "DOMAIN":                                                        # the strict file says what it stands for
            site = re.search(rf"^ +{name}: (\S+?)\$\{{DOMAIN:", strict, re.M)[1] + "{$DOMAIN}"
        sites.add(site.replace("{$DOMAIN}", "${DomainName}"))
    records = {p["Name"].get("Fn::Sub", "${DomainName}") for p in _of_type(_template("solace-staging.yaml"), "AWS::Route53::RecordSet").values()}
    assert len(sites) == 5 and records == sites
    # and the owner who makes them by hand is told of each
    by_hand = re.search(r"- \*\*DNS\.\*\*(.*?)\n- ", _section("## 2."), re.S)[1]
    assert set(re.findall(r"`([a-z]+)`", by_hand)) == {s.split(".")[0] for s in sites if not s.startswith("$")}


def test_only_ports_that_somebody_answers_on_are_open():
    (group,) = _of_type(_template("solace-staging.yaml"), "AWS::EC2::SecurityGroup").values()
    assert [(r["IpProtocol"], r["FromPort"], r["ToPort"]) for r in group["SecurityGroupIngress"]] == [("tcp", 80, 80), ("tcp", 443, 443)]
    assert re.search(r"^ +protocols h1 h2$", (REPO / "Caddyfile").read_text(encoding="utf-8"), re.M)       # h3 would need UDP


# --- the mail stack ---------------------------------------------------------------------------------

def test_the_mail_stack_verifies_the_domain_and_makes_its_records():
    template = _template("solace-mail.yaml")
    (identity,) = _of_type(template, "AWS::SES::EmailIdentity").values()
    assert identity["EmailIdentity"] == {"Ref": "DomainName"} and identity["DkimAttributes"] == {"SigningEnabled": True}
    records = [(n, r) for n, r in template["Resources"].items() if r["Type"] == "AWS::Route53::RecordSet"]
    assert len(records) == 3 and {r["Condition"] for _, r in records} == {"HasZone"}
    assert template["Conditions"] == {"HasZone": {"Fn::Not": [{"Fn::Equals": [{"Ref": "HostedZoneId"}, ""]}]}}
    for number, (_, record) in enumerate(records, 1):
        p = record["Properties"]
        assert (p["Type"], p["HostedZoneId"]) == ("CNAME", {"Ref": "HostedZoneId"})
        assert p["Name"] == {"Fn::GetAtt": f"MailIdentity.DkimDNSTokenName{number}"}
        assert p["ResourceRecords"] == [{"Fn::GetAtt": f"MailIdentity.DkimDNSTokenValue{number}"}]
        # without a zone the owner makes them by hand
        assert template["Outputs"][f"DkimRecord{number}"]["Value"] == {
            "Fn::Sub": f"${{MailIdentity.DkimDNSTokenName{number}}} CNAME ${{MailIdentity.DkimDNSTokenValue{number}}}"}
        assert "Condition" not in template["Outputs"][f"DkimRecord{number}"]
    parameters = template["Parameters"]
    assert "Default" not in parameters["DomainName"] and "Default" not in parameters["SenderAddress"]
    assert parameters["HostedZoneId"]["Default"] == ""


def test_the_mail_user_may_only_send_from_the_one_address():
    template = _template("solace-mail.yaml")
    assert {r["Type"] for r in template["Resources"].values()} == {"AWS::SES::EmailIdentity", "AWS::Route53::RecordSet", "AWS::IAM::User"}
    (user,) = _of_type(template, "AWS::IAM::User").values()
    assert user["UserName"] == "solace-staging-mail-sender" and not {"ManagedPolicyArns", "Groups", "LoginProfile"} & set(user)
    policies = [_resolved(p["PolicyDocument"]) for p in user["Policies"]]
    # the whole of it, because its key lives long: one more statement or policy is a decision
    assert policies == [{"Version": "2012-10-17", "Statement": [{
        "Effect": "Allow", "Action": "ses:SendRawEmail", "Resource": f"arn:aws:ses:us-east-1:{ACCOUNT}:identity/*",
        "Condition": {"StringEquals": {"ses:FromAddress": "alerts@example.com"}}}]}]
    ours = {"ses:FromAddress": "alerts@example.com"}
    identity = f"arn:aws:ses:us-east-1:{ACCOUNT}:identity/"
    # in the sandbox SES asks for the identity of the recipient as well
    for name in ("example.com", "oncall@example.org"):
        assert decide(policies, "ses:SendRawEmail", identity + name, ours) == "allowed"
        assert decide(policies, "ses:SendRawEmail", identity + name, {"ses:FromAddress": "ceo@example.com"}) == "implicitDeny"
        assert decide(policies, "ses:SendRawEmail", identity + name) == "implicitDeny"
    for action, arn in (("ses:SendEmail", identity + "example.com"), ("ses:DeleteEmailIdentity", identity + "example.com"),
                        ("ses:SendRawEmail", f"arn:aws:ses:eu-west-1:{ACCOUNT}:identity/example.com"),
                        ("iam:CreateAccessKey", f"arn:aws:iam::{ACCOUNT}:user/solace-staging-mail-sender"), ("sts:AssumeRole", ROLE)):
        assert decide(policies, action, arn, ours) == "implicitDeny", action


@pytest.mark.parametrize("name,parameter,good,bad", [
    ("solace-mail.yaml", "DomainName", ["example.com", "mail.example.com"], ["", "Example.com", "https://example.com", "example.com."]),
    ("solace-mail.yaml", "HostedZoneId", ["", "Z11111112222222333333"], ["/hostedzone/Z1", "*"]),
    ("solace-mail.yaml", "SenderAddress", ["alerts@example.com"], ["", "*@example.com", "alerts", "a@b.org, c@d.org", "A <a@example.com>"]),
    ("solace-staging-watch.yaml", "OnCallEmail", ["oncall@example.com"], ["", "oncall", "a@b.org, c@d.org"]),
    ("solace-staging-watch.yaml", "HostStackName", ["solace-staging"], ["", "solace staging", "*"])])
def test_a_wrong_parameter_of_a_side_stack_is_refused(name, parameter, good, bad):
    pattern = _template(name)["Parameters"][parameter]["AllowedPattern"]
    assert [v for v in good if not re.fullmatch(pattern, v)] == [] and [v for v in bad if re.fullmatch(pattern, v)] == []


# --- the watcher outside the host --------------------------------------------------------------------

def test_a_missing_or_bad_heartbeat_mails_the_person_on_call():
    template = _template("solace-staging-watch.yaml")
    assert {r["Type"] for r in template["Resources"].values()} == {"AWS::SNS::Topic", "AWS::CloudWatch::Alarm", "AWS::Budgets::Budget"}
    alarms = {a["MetricName"]: a for a in _of_type(template, "AWS::CloudWatch::Alarm").values()}
    assert set(alarms) == {"AlertPathOk", "MailRelayOk", "EdgeOk"}
    for alarm in alarms.values():
        assert alarm["Namespace"] == "SolaceStaging"
        assert alarm["Dimensions"] == [{"Name": "Stack", "Value": {"Ref": "HostStackName"}}]      # a new host changes nothing
        assert (alarm["Statistic"], alarm["ComparisonOperator"], alarm["Threshold"]) == ("Minimum", "LessThanThreshold", 1)
        assert alarm["Period"] * alarm["EvaluationPeriods"] == 15 * 60 and "DatapointsToAlarm" not in alarm
        assert alarm["TreatMissingData"] == "breaching" and alarm["AlarmActions"] == [{"Ref": "WatchTopic"}]
        assert alarm.get("ActionsEnabled", True) is True
    assert template["Parameters"]["HostStackName"]["Default"] == "solace-staging"
    # a topic of its own: the one of the host stack goes when that stack goes, and it is no relay that the host uses
    (topic,) = _of_type(template, "AWS::SNS::Topic").values()
    assert topic["Subscription"] == [{"Protocol": "email", "Endpoint": {"Ref": "OnCallEmail"}}]
    assert "Default" not in template["Parameters"]["OnCallEmail"]
    names = [a["AlarmName"]["Fn::Sub"].replace("${AWS::StackName}", "solace-staging-watch") for a in alarms.values()]
    assert sorted(names) == sorted(WATCH_ALARMS)


def test_the_budget_mails_twice_and_covers_the_host():
    template = _template("solace-staging-watch.yaml")
    (budget,) = _of_type(template, "AWS::Budgets::Budget").values()
    data = budget["Budget"]
    assert (data["BudgetType"], data["TimeUnit"]) == ("COST", "MONTHLY")
    assert data["BudgetLimit"] == {"Amount": {"Ref": "MonthlyBudgetUsd"}, "Unit": "USD"}
    assert template["Parameters"]["MonthlyBudgetUsd"]["Default"] == 200          # the host alone is about 157 USD a month
    assert [(n["Notification"]["NotificationType"], n["Notification"]["ComparisonOperator"], n["Notification"]["Threshold"],
             n["Notification"]["ThresholdType"], n["Subscribers"]) for n in budget["NotificationsWithSubscribers"]] == [
        ("ACTUAL", "GREATER_THAN", limit, "PERCENTAGE", [{"SubscriptionType": "EMAIL", "Address": {"Ref": "OnCallEmail"}}])
        for limit in (80, 100)]
    assert "create-budget" not in DEPLOY


def test_the_owner_can_silence_the_watcher_and_turns_it_on_again():
    silence = _section("### 3.1", "\n## ")
    lines = [line for b in _blocks("powershell", silence) for line in b.splitlines()]
    (off,), (on,) = ([line for line in lines if f"aws cloudwatch {verb}-alarm-actions" in line] for verb in ("disable", "enable"))
    (look,) = (line for line in lines if "describe-alarms" in line)
    for line in (off, on):
        assert re.search(r"--alarm-names (.+?) --", line)[1].split() == WATCH_ALARMS and "<ADMIN_PROFILE>" in line
    assert "ActionsEnabled" in look and lines.index(off) < lines.index(look) < lines.index(on)
    flat = " ".join(silence.split())
    # an alarm mails when it changes its state: one that is already on when the mails come back stays silent
    assert "changes its state" in flat and "Only when all three say `OK`" in flat
    # and every planned stop sends the owner here
    planned = [_section("**Does the stack run already**", "\n### "), _section("- **A new host on purpose**"),
               _section("## 8. Teardown", "To revoke the deployer grant")]
    planned.append((REPO / "docs/runbooks/deploy.md").read_text(encoding="utf-8").split("\n## Stop the services in order", 1)[1].split("\n## ", 1)[0])
    assert [n for n, text in enumerate(planned) if "3.1" not in text] == []
    # and back again: a watcher that stays silent hides a dead alert path, so each place says it after its last command
    for text in planned:
        silenced = min(text.index(word) for word in ("silence the watcher", "[silence", "First silence") if word in text)
        assert re.search(r"switch (?:the watcher|it|its mails) on\s+again", text[silenced:]), text[:80]
    release = planned[0]
    assert release.index("docker compose ps -a") < release.index("must become `healthy`") < release.index("switch the watcher on again")
    # "the first line" of 3.1 is the one that switches the mails off
    assert "first line" not in flat and "Then run the `describe-alarms` line again" in flat


# --- the order for the owner ------------------------------------------------------------------------

def _order():
    first = DEPLOY.split("\n## ", 2)[1]
    assert first.startswith("The order for the owner\n")
    rows = [[c.strip() for c in line.strip("|").split(" | ")] for line in first.splitlines() if re.match(r"\| \d+ \|", line)]
    return first, rows


def test_the_first_section_is_the_order_and_every_step_says_what_it_needs():
    first, rows = _order()
    assert [int(r[0]) for r in rows] == list(range(1, len(rows) + 1)) and 10 <= len(rows) <= 15
    assert all(len(r) == 3 and r[1] and r[2] for r in rows)
    text = " ".join(first.split())
    for item in ("X-01", "X-03", "X-05", "X-06", "X-07", "X-08"):
        assert item in text, item

    def step(words):
        (number,) = (int(r[0]) for r in rows if words in r[1])
        return number
    # the budget and the watcher come with the host that costs the money; the gate needs no secret, so it does not wait for X-07
    assert step("`stack grant`") < step("`stack mail`") < step("`stack host`") <= step("`stack watch`") < step("release_gate.ps1")
    assert step("release_gate.ps1") < step("`secrets-shell`") < step("`ship") < step("`first-start`") < step("`drill`")
    assert "X-07" not in rows[step("release_gate.ps1") - 1][2]
    for path in ("docs/release/PRR.md", "docs/mvp/OPEN-ITEMS.md"):
        assert "aws-staging/DEPLOY.md#the-order-for-the-owner)" in (REPO / path).read_text(encoding="utf-8"), path


def _part(number):
    """The text of a numbered section of DEPLOY.md, such as ``1`` or ``0.4``."""
    return _section(f"### {number} ", "\n### ") if "." in number else _section(f"## {number}. ")


def test_no_step_before_the_grant_uses_the_profile_of_the_deployer():
    # until `stack grant` and `check-grant` are done that user may do nothing here, and the owner would be stuck with an access error
    _, rows = _order()
    grant = next(i for i, row in enumerate(rows) if "`stack grant`" in row[1])
    linked = [n for row in rows[:grant] for part in re.findall(r"sections? (\d[\d., and]*)", " ".join(row)) for n in re.findall(r"\d+(?:\.\d+)?", part)]
    assert "1" in linked                                   # the subnet of the settings file
    for number in linked:
        text = _part(number)
        calls = {kind: [line for b in _blocks(kind, text) for line in b.splitlines() if re.search(r"\baws [a-z0-9]+ ", line)] for kind in ("bash", "powershell")}
        assert calls["bash"] and calls["powershell"], number                      # the settings are filled in from PowerShell
        assert [line for line in calls["bash"] if '--profile "$ADMIN"' not in line] == []
        assert [line for line in calls["powershell"] if "--profile <ADMIN_PROFILE>" not in line or line.endswith("`")] == []
        assert "$PROFILE" not in "".join(_blocks(text=text)) and "admin profile" in text


def test_the_owner_sets_both_profile_names_before_any_block_uses_them():
    # a new shell knows neither: the aws program would get an empty name
    first, _ = _order()
    names = "\n".join(_blocks(text=first))
    assert re.findall(r"^(\w+)=", names, re.M) == ["PROFILE", "ADMIN"] and "medcodex-local" in names
    assert "every new" in " ".join(first.split("**The shells.**", 1)[1].split())


def test_a_new_host_gets_the_code_and_the_secrets_before_anything_else_is_practised():
    # code, settings and secrets are on the root disk and in memory; only the data volume moves to the new host
    _, rows = _order()
    ship, start = (next(row[0] for row in rows if words in row[1]) for words in ("`ship ", "`first-start`"))
    again = f"steps {ship} and {start}"
    (row,) = (row[1] for row in rows if "`replace-host`" in row[1])
    places = [row.index(words) for words in ("`replace-host`", again, "on again", "rotation", "rollback")]
    assert places == sorted(places)
    (repair,) = re.findall(r"^When a repair in steps.*?(?=\n\n)", DEPLOY, re.M | re.S)
    assert again in " ".join(repair.split()) and "on again" in repair
    bullet = " ".join(_section("- **A new host on purpose**", "\n## ").split())
    after = bullet.split("mounts the volume as it is", 1)[1]
    assert "sections 5 and 6" in after and after.index("sections 5 and 6") < after.index("on again")


TOOL = {"init", "preflight", "stack", "check-grant", "models", "secrets-shell", "smtp-credentials", "ship", "session", "status", "replace-host"}


def test_the_way_with_the_tool_uses_its_commands_only():
    text = DEPLOY + (REPO / "docs/runbooks/secrets.md").read_text(encoding="utf-8")      # that one has the shell for the secrets
    calls = re.findall(r"^.*-m deploy\.aws.*$", text, re.M)
    assert {re.search(r"\.venv\\Scripts\\python\.exe -m deploy\.aws ([a-z-]+)", c)[1] for c in calls} == TOOL
    for number in ("### 0.1", "### 0.2", "### 0.4", "## 2. ", "### 2.1", "## 3.", "## 4.", "## 5."):       # first the tool, then by hand
        part = _section(number, "\n## " if number == "## 4." else "\n#")
        assert "deploy.aws" in part and ("```bash" not in part or part.index("deploy.aws") < part.index("```bash")), number
    assert set(re.findall(r"solace-host\.sh ([a-z-]+)", DEPLOY)) == {"unlock", "first-start", "check", "drill"}


def test_the_owner_hears_of_the_plugin_and_of_the_shell_that_it_needs():
    runbook = (REPO / "docs/runbooks/deploy.md").read_text(encoding="utf-8")
    for text in (DEPLOY, runbook):
        before = text[:text.index("aws ssm start-session")]
        assert "Session Manager plugin" in before and "PowerShell" in before
    assert "install-plugin-windows.html" in DEPLOY


def test_what_is_not_proved_is_marked():
    # an owner who reads a guess as a fact loses a day with it
    for text in ("the use-case form", "`aws-marketplace:Subscribe`", "`EnvironmentName`", "replaced by this guide"):
        assert text in " ".join(DEPLOY.split()), text
    never = " ".join(_section("### 2.1", "\n## ").split())
    assert re.search(r"Never change `EnvironmentName`[^.]*\.\*\* .*new stack", never)


def test_the_secrets_runbook_has_a_way_for_windows():
    text = (REPO / "docs/runbooks/secrets.md").read_text(encoding="utf-8")
    part = " ".join(text.split("### Create the file of an environment", 1)[1].split("\n### ", 1)[0].split())
    assert part.index("On Windows") < part.index("docker run --rm -it")
    assert "-m deploy.aws secrets-shell" in part and "0777" in part and "/dev/shm/" in part      # noqa: S108  the text of a document
    (start,) = (b for b in _blocks("powershell", text) if "docker run" in b)
    assert '"${PWD}:/src"' in start and "--network none" in start and "$(id" not in start
    escrow = " ".join(text.split("### Escrow", 1)[1].split("\n### ", 1)[0].split())
    assert "[On Windows](#on-windows)" in escrow
    # each shell that the page opens on a workstation has its way: the one of a recovery also needs a directory in memory
    windows = " ".join(text.split("#### On Windows", 1)[1].split("\n### ", 1)[0].split())
    shells = [b for b in _blocks(text=text) if "docker run --rm -it" in b]
    wanted = {mount for b in shells for mount in re.findall(r'--tmpfs "(/\w+:mode=\d+)', b)}
    assert len(shells) == 2 and wanted == {"/plain:mode=0700"} == set(re.findall(r'--tmpfs "([^"]+)"', start))
    recovery = escrow.split("**When the SOPS file is lost as well,**", 1)[1].split("**When a custodian leaves,**", 1)[0]
    assert "[On Windows](#on-windows)" in recovery.split("docker run", 1)[0]
    # and every private key that a block hands to a command gets its copy, because the folder shows it as readable by all
    keys = {k for b in _blocks(text=text) for k in re.findall(r"(?:SOPS_AGE_KEY_FILE=|--identity )/keys/(\S+)", b)}
    assert keys == {"staging.agekey", "staging-2.agekey", "escrow.agekey", "escrow.pem"}
    assert [k for k in sorted(keys) if f"`{k}`" not in windows and f"/keys/{k} " not in windows] == []
    assert "`caddy hash-password`" in windows              # that line has no path, so it works as it is


def test_a_key_that_is_made_on_windows_is_not_written_to_memory():
    # /dev/shm is gone with the shell: a new key that is written there is lost, and with it whatever is encrypted for it
    text = (REPO / "docs/runbooks/secrets.md").read_text(encoding="utf-8")
    makes = r"age-keygen -o|key_escrow keygen --identity"
    making = [b for b in _blocks(text=text) if re.search(makes, b)]
    made = {k for b in making for k in re.findall(rf"(?:{makes}|SOPS_AGE_KEY_FILE=)\s*(/\S+)", b)}
    assert made == {f"/keys/{k}" for k in ("staging.agekey", "staging-2.agekey", "escrow.agekey", "escrow.pem")}
    windows = " ".join(text.split("#### On Windows", 1)[1].split("\n### ", 1)[0].split())
    # the rule that puts /dev/shm/ into a block is for a block that reads a key, and the exception stands before it
    rule = re.search(r"in every other block that says `/keys/` for one of them, in `SOPS_AGE_KEY_FILE` or after `--identity`, write `/dev/shm/`", windows)
    assert rule, "the rule does not leave out the blocks that make a key"
    before = windows[:rule.start()]
    exception = re.search(r"\*\*Type a block that makes a key as it stands\*\*, with `/keys/`(.*?)\. ", before)
    assert exception, "nothing says that a new key goes to /keys/"
    named = re.findall(r"`([^`]+)`", exception[1])
    assert named == ["age-keygen -o", "deploy.key_escrow keygen"]
    assert [b for b in making if not any(command in b for command in named)] == []
    assert "/dev/shm/` is gone when you leave the shell" in before      # noqa: S108  the text of a document
    # so such a block may not also hand a key to a command that refuses what the folder shows as readable by all
    assert [b for b in making if re.search(r"render_secrets|key_escrow (?!keygen)|(?:^|[|&] )sops ", b, re.M)] == []


def test_the_open_items_and_the_checklist_name_the_four_policies():
    items = (REPO / "docs/mvp/OPEN-ITEMS.md").read_text(encoding="utf-8")
    grant, = (line for line in items.splitlines() if line.startswith("| X-01 |"))
    assert "four policy files" in grant and "check-grant" in grant and "option 2 in" not in grant
    checklist = (REPO / "docs/release/PRR.md").read_text(encoding="utf-8")
    gate = checklist.split("\n## Gate runs", 1)[1]
    assert "X-01" in gate and "X-07" not in gate
    assert "solace-staging-watch" in checklist
