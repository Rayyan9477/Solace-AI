"""D-25/D-04/D-07/D-12: the deployer policy the owner attaches to MedCodex-Local covers the decided design and grants no
secret store; the instance role may invoke only the chosen Bedrock models, has no secret-store or SES permission, and
containers reach it through IMDSv2; secrets land on a root-only tmpfs; the deploy doc records the owner actions."""
import fnmatch
import json
import re
import subprocess
import sys

import jmespath
import pytest

from tests.deploy.conftest import REPO

AWS_DIR = REPO / "infrastructure/aws-staging"
TEMPLATE = AWS_DIR / "solace-staging.yaml"
POLICY_FILE = AWS_DIR / "solace-staging-deployer-policy.json"
POLICY = json.loads(POLICY_FILE.read_text(encoding="utf-8"))
DEPLOY = (AWS_DIR / "DEPLOY.md").read_text(encoding="utf-8")
ACCOUNT = "253025918446"
EC2 = f"arn:aws:ec2:us-east-1:{ACCOUNT}:"
STAGING_ROLES = f"arn:aws:iam::{ACCOUNT}:role/solace-staging-*"
SSM_CORE = "arn:aws:iam::aws:policy/AmazonSSMManagedInstanceCore"
BOUNDARY = f"arn:aws:iam::{ACCOUNT}:policy/solace-staging-boundary"
# names and paths that would hand a container AWS credentials other than the instance role (handed over by WS-03.19)
CREDENTIAL_FILE_NAMES = {"AWS_SHARED_CREDENTIALS_FILE", "AWS_CONFIG_FILE", "AWS_WEB_IDENTITY_TOKEN_FILE"}

def _runbook_policy(name):
    """The policy document that DEPLOY.md 0.1 has the owner write to ``/tmp/<name>.json``."""
    found = re.findall(rf"^cat >/tmp/{name}\.json <<'JSON'\n(.*?)^JSON$", DEPLOY, re.M | re.S)
    assert len(found) == 1, f"DEPLOY.md has {len(found)} documents named {name}"
    return json.loads(found[0])

def _deployer():
    """Every statement MedCodex-Local gets: the JSON file and the role policy of the runbook."""
    return POLICY["Statement"] + _runbook_policy("solace-staging-roles")["Statement"]

def _list(value):
    return [value] if isinstance(value, str | dict) else list(value or [])

def _acts(stmt):
    return _list(stmt.get("Action"))

def _policy_actions():
    return {a: s for s in _deployer() for a in _acts(s)}

def _granting(action):
    return [s for s in _deployer() if action in _acts(s)]

def _grants(action, arn):
    """The policy statements that name ``action`` and whose resources match ``arn``."""
    return [s for s in _granting(action) if any(fnmatch.fnmatchcase(arn, r) for r in _list(s["Resource"]))]

def _role_statements(t):
    res = t["Resources"]
    stmts = [s for p in res["InstanceRole"]["Properties"].get("Policies", []) for s in p["PolicyDocument"]["Statement"]]
    return stmts + [s for r in res.values() if r["Type"] == "AWS::IAM::RolePolicy"
                    for s in r["Properties"]["PolicyDocument"]["Statement"]]

def _user_data(t):
    return t["Resources"]["Instance"]["Properties"]["UserData"]["Fn::Base64"]["Fn::Sub"]

# --- the deployer policy ---------------------------------------------------------------------------

def test_policy_is_a_managed_policy_for_the_existing_user():
    # IAM refuses the Id element in an identity-based policy, so the name lives in the create-policy command
    assert set(POLICY) == {"Version", "Statement"}
    assert re.search(r"create-policy\s.*?--policy-name SolaceStagingDeployerForMedCodexLocal\b", DEPLOY, re.S)
    for doc in (POLICY, _runbook_policy("solace-staging-roles"), _runbook_policy("solace-staging-boundary")):
        assert set(doc) == {"Version", "Statement"} and doc["Version"] == "2012-10-17"
        assert len(json.dumps(doc, separators=(",", ":"))) <= 6144  # IAM managed-policy size limit
    assert "MedCodex-Local" in DEPLOY and "attach-user-policy" in DEPLOY
    assert "three managed policies" not in DEPLOY

def test_policy_statement_ids_are_unique_and_valid():
    statements = _deployer()
    sids = [s["Sid"] for s in statements]
    assert len(set(sids)) == len(sids) and all(re.fullmatch(r"[A-Za-z0-9]+", s) for s in sids)
    assert all(s["Effect"] == "Allow" and "NotAction" not in s and "NotResource" not in s for s in statements)

def _when(equals):
    return {"StringEquals": equals}

# Sid -> (resources, condition) of every statement the deployer gets. A wider ARN, a lost condition or an extra
# statement in the grant of a long-lived access key has to be a decision, so it fails here first.
SCOPES = {
    "Stacks": ([f"arn:aws:cloudformation:us-east-1:{ACCOUNT}:stack/solace-staging*/*"], None),
    "UnscopedReads": (["*"], None),
    "LaunchTagged": ([EC2 + "instance/*", EC2 + "volume/*"], _when({"aws:RequestTag/Project": "solace-staging"})),
    "LaunchAmazonImage": (["arn:aws:ec2:us-east-1::image/*"], _when({"ec2:Owner": "amazon"})),
    "LaunchWithTaggedSecurityGroup": ([EC2 + "security-group/*"], _when({"aws:ResourceTag/Project": "solace-staging"})),
    "LaunchInputs": ([EC2 + "subnet/*", EC2 + "network-interface/*"], None),
    "CreateTaggedSecurityGroup": ([EC2 + "security-group/*"], _when({"aws:RequestTag/Project": "solace-staging"})),
    "CreateSecurityGroupInVpc": ([EC2 + "vpc/*"], None),
    "TagOnCreate": ([EC2 + "*/*"], _when({"aws:RequestTag/Project": "solace-staging",
                                          "ec2:CreateAction": ["RunInstances", "CreateSecurityGroup"]})),
    "ManageTagged": ([EC2 + "instance/*", EC2 + "security-group/*", EC2 + "volume/*"],
                     _when({"aws:ResourceTag/Project": "solace-staging"})),
    "HostSessions": ([EC2 + "instance/*"], _when({"ssm:resourceTag/Project": "solace-staging"})),
    "SessionDocument": ([f"arn:aws:ssm:us-east-1:{ACCOUNT}:document/SSM-SessionManagerRunShell"], None),
    "CommandDocument": (["arn:aws:ssm:us-east-1::document/AWS-RunShellScript", "arn:aws:s3:::solace-staging-*"], None),
    "OwnSessions": ([f"arn:aws:ssm:us-east-1:{ACCOUNT}:session/${{aws:username}}-*"], None),
    "PublicAmiParameter": (["arn:aws:ssm:us-east-1::parameter/aws/service/ami-amazon-linux-latest/*"], None),
    "ArtifactBucket": (["arn:aws:s3:::solace-staging-*"], None),
    "Artifacts": (["arn:aws:s3:::solace-staging-*/*"], _when({"aws:ResourceAccount": ACCOUNT})),
    "MailIdentity": ([f"arn:aws:ses:us-east-1:{ACCOUNT}:identity/*"], None),
    "SolaceStagingBudgets": ([f"arn:aws:budgets::{ACCOUNT}:budget/solace-staging-*"], None),
    "SolaceStagingBoundedRoles": ([STAGING_ROLES], _when({"iam:PermissionsBoundary": BOUNDARY})),
    "SolaceStagingAttachSsmCoreOnly": ([STAGING_ROLES], _when({"iam:PolicyARN": SSM_CORE,
                                                                "iam:PermissionsBoundary": BOUNDARY})),
    "SolaceStagingInstanceProfile": ([STAGING_ROLES, f"arn:aws:iam::{ACCOUNT}:instance-profile/solace-staging-*"], None),
    "SolaceStagingPassRoleToEc2": ([STAGING_ROLES], _when({"iam:PassedToService": "ec2.amazonaws.com"})),
}

def test_every_deployer_statement_keeps_its_scope():
    assert {s["Sid"]: (_list(s["Resource"]), s.get("Condition")) for s in _deployer()} == SCOPES

def test_deployer_wildcard_actions_only_read():
    # a name such as iam:Put* would slip past every check here that compares action names
    wild = {a for s in _deployer() for a in _acts(s) if not re.fullmatch(r"[a-z0-9]+:[A-Z][A-Za-z0-9]+", a)}
    assert wild == {"cloudformation:DescribeStack*", "ec2:DescribeLaunchTemplate*", "ec2:DescribeSecurityGroup*",
                    "s3:Get*Configuration", "s3:GetBucket*"}

def test_deployer_iam_actions_are_exactly_the_reviewed_ones():
    # no trust-policy update, no boundary change, no write on any managed policy (the boundary is one)
    granted = {s["Sid"]: set(_acts(s)) for s in _deployer() if any(a.startswith("iam:") for a in _acts(s))}
    assert granted == {
        "SolaceStagingBoundedRoles": {"iam:CreateRole", "iam:PutRolePolicy"},
        "SolaceStagingAttachSsmCoreOnly": {"iam:AttachRolePolicy"},
        "SolaceStagingPassRoleToEc2": {"iam:PassRole"},
        "SolaceStagingInstanceProfile": {
            "iam:DeleteRole", "iam:GetRole", "iam:TagRole", "iam:UntagRole", "iam:DeleteRolePolicy", "iam:GetRolePolicy",
            "iam:ListRolePolicies", "iam:ListAttachedRolePolicies", "iam:DetachRolePolicy", "iam:CreateInstanceProfile",
            "iam:DeleteInstanceProfile", "iam:GetInstanceProfile", "iam:AddRoleToInstanceProfile",
            "iam:RemoveRoleFromInstanceProfile"}}

def test_no_role_gets_permissions_without_the_boundary(cfn_template):
    # otherwise the user creates a role that trusts the user itself, gives it "*" and is account administrator
    for action in ("iam:CreateRole", "iam:PutRolePolicy", "iam:AttachRolePolicy"):
        assert [s["Condition"]["StringEquals"].get("iam:PermissionsBoundary") for s in _granting(action)] == [BOUNDARY]
    roles = [r["Properties"] for r in cfn_template["Resources"].values() if r["Type"] == "AWS::IAM::Role"]
    assert [r["PermissionsBoundary"] for r in roles] == [
        {"Fn::Sub": "arn:${AWS::Partition}:iam::${AWS::AccountId}:policy/solace-staging-boundary"}]

# AmazonSSMManagedInstanceCore (v2) without ssm:GetParameter and ssm:GetParameters: the host reads no parameter (D-07)
SSM_CORE_ACTIONS = {
    "ssm:DescribeAssociation", "ssm:GetDeployablePatchSnapshotForInstance", "ssm:GetDocument", "ssm:DescribeDocument",
    "ssm:GetManifest", "ssm:ListAssociations", "ssm:ListInstanceAssociations", "ssm:PutInventory",
    "ssm:PutComplianceItems", "ssm:PutConfigurePackageResult", "ssm:UpdateAssociationStatus",
    "ssm:UpdateInstanceAssociationStatus", "ssm:UpdateInstanceInformation", "ssmmessages:CreateControlChannel",
    "ssmmessages:CreateDataChannel", "ssmmessages:OpenControlChannel", "ssmmessages:OpenDataChannel",
    "ec2messages:AcknowledgeMessage", "ec2messages:DeleteMessage", "ec2messages:FailMessage", "ec2messages:GetEndpoint",
    "ec2messages:GetMessages", "ec2messages:SendReply"}

def test_the_boundary_allows_only_what_the_host_may_ever_hold(cfn_template):
    statements = _runbook_policy("solace-staging-boundary")["Statement"]
    assert all(s["Effect"] == "Allow" and set(s) <= {"Sid", "Effect", "Action", "Resource", "Condition"}
               for s in statements)
    held = {s["Sid"]: (set(_acts(s)), _list(s["Resource"]), s.get("Condition")) for s in statements}
    assert len(held) == len(statements) and held == {
        "SsmCore": (SSM_CORE_ACTIONS, ["*"], None),
        "BedrockInvoke": ({"bedrock:InvokeModel", "bedrock:InvokeModelWithResponseStream"},
                          ["arn:aws:bedrock:*::foundation-model/*", f"arn:aws:bedrock:*:{ACCOUNT}:inference-profile/*",
                           f"arn:aws:bedrock:*:{ACCOUNT}:application-inference-profile/*"], None),
        "ArtifactObjects": ({"s3:GetObject", "s3:PutObject", "s3:PutObjectAcl"}, ["arn:aws:s3:::solace-staging-*/*"],
                            _when({"aws:ResourceAccount": ACCOUNT})),
        "BucketKeyThroughS3": ({"kms:Decrypt", "kms:GenerateDataKey"}, [f"arn:aws:kms:us-east-1:{ACCOUNT}:key/*"],
                               _when({"kms:ViaService": "s3.us-east-1.amazonaws.com"}))}
    # a boundary cuts off whatever it does not name, so the template may allow the role nothing else
    allowed = {a for s in _role_statements(cfn_template) if s["Effect"] == "Allow" for a in _acts(s)}
    assert allowed <= set().union(*(acts for acts, _, _ in held.values()))

def test_policy_covers_the_decided_design():
    needed = {"cloudformation:CreateStack", "cloudformation:DescribeStacks", "cloudformation:UpdateStack",
              "cloudformation:DeleteStack", "ec2:RunInstances", "ec2:DescribeInstances", "ssm:StartSession",
              "ssm:SendCommand", "ssm:GetCommandInvocation", "ssm:DescribeInstanceInformation", "ssm:GetDocument",
              "iam:CreateRole", "iam:PassRole", "s3:CreateBucket",
              "s3:PutObject", "bedrock:ListFoundationModels", "bedrock:ListInferenceProfiles",
              "ses:CreateEmailIdentity", "ses:GetEmailIdentity"}
    assert sorted(needed - set(_policy_actions())) == []

def test_policy_covers_what_cloudformation_does_for_the_artifact_bucket():
    # CloudFormation acts with the deployer's rights, so every bucket property of the template needs its own action
    needed = {"s3:PutBucketTagging", "s3:PutEncryptionConfiguration", "s3:PutBucketVersioning",
              "s3:PutBucketPublicAccessBlock", "s3:PutLifecycleConfiguration", "s3:PutBucketPolicy",
              "s3:DeleteBucketPolicy", "s3:DeleteBucket", "s3:ListBucket"}
    bucket = "arn:aws:s3:::solace-staging-artifactbucket-abc"
    assert sorted(a for a in needed if not _grants(a, bucket)) == []

def test_policy_grants_no_secret_store_and_no_static_keys():
    acts = _policy_actions()
    assert [a for a in acts if a == "*" or a.endswith(":*") or a.startswith("secretsmanager:")] == []
    assert not {"iam:CreateUser", "iam:CreateAccessKey", "ssm:PutParameter", "ssm:GetParametersByPath"} & set(acts)
    for a in ("ssm:GetParameter", "ssm:GetParameters"):
        for stmt in _granting(a):
            assert all("parameter/aws/service/ami-amazon-linux-latest/" in r for r in _list(stmt["Resource"]))
    (pass_role,) = _granting("iam:PassRole")
    assert pass_role["Condition"]["StringEquals"]["iam:PassedToService"] == "ec2.amazonaws.com"
    assert _list(pass_role["Resource"]) == [f"arn:aws:iam::{ACCOUNT}:role/solace-staging-*"]

def test_unscoped_statements_only_read():
    # "*" is only for actions with no resource scoping, and none of those may change anything
    wide = {a for s in POLICY["Statement"] if "*" in _list(s["Resource"]) for a in _acts(s)}
    assert wide and [a for a in sorted(wide) if not re.match(r"[a-z0-9]+:(Describe|List|Get|Validate)", a)] == []
    # s3:GetObject or dynamodb:GetItem would also look like a read: beyond names and states, only these
    assert {a for a in wide if not re.match(r"[a-z0-9]+:(Describe|List)", a)} == {
        "cloudformation:ValidateTemplate", "cloudformation:GetTemplateSummary", "ssm:GetCommandInvocation",
        "bedrock:GetFoundationModel", "bedrock:GetInferenceProfile", "ses:GetAccount"}
    assert "ec2:DescribeInstanceAttribute" not in wide   # it returns UserData

def test_only_tagged_instances_can_be_launched_or_managed(cfn_template):
    tagged = {"StringEquals": {"aws:RequestTag/Project": "solace-staging"}}
    for arn in (EC2 + "instance/i-1", EC2 + "volume/vol-1"):
        assert [s["Condition"] for s in _grants("ec2:RunInstances", arn)] == [tagged], arn
    # the root volume meets that condition only because the instance hands its tags on at launch
    assert cfn_template["Resources"]["Instance"]["Properties"]["PropagateTagsToVolumeOnCreation"] is True
    # these existing resources carry no request tag: with only a tag condition here every launch is refused
    for arn in (EC2 + "subnet/s-1", EC2 + "network-interface/eni-1"):
        assert [s for s in _grants("ec2:RunInstances", arn) if "Condition" not in s], arn
    # a private image or another project's security group would open that project's disk or network to the host
    assert [s["Condition"] for s in _grants("ec2:RunInstances", "arn:aws:ec2:us-east-1::image/ami-1")] == [
        {"StringEquals": {"ec2:Owner": "amazon"}}]
    assert [s["Condition"] for s in _grants("ec2:RunInstances", EC2 + "security-group/sg-1")] == [
        {"StringEquals": {"aws:ResourceTag/Project": "solace-staging"}}]
    # so the stack may use only its own tagged group and an image that Amazon owns
    group = cfn_template["Resources"]["SecurityGroup"]["Properties"]
    assert {"Key": "Project", "Value": "solace-staging"} in group["Tags"]
    assert cfn_template["Resources"]["Instance"]["Properties"]["SecurityGroupIds"] == [{"Ref": "SecurityGroup"}]
    assert cfn_template["Parameters"]["LatestAmiId"]["Default"].startswith("/aws/service/ami-amazon-linux-latest/")
    assert [s["Condition"] for s in _grants("ec2:CreateSecurityGroup", EC2 + "security-group/sg-1")] == [tagged]
    assert [s for s in _grants("ec2:CreateSecurityGroup", EC2 + "vpc/vpc-1") if "Condition" not in s]
    for action in ("ec2:TerminateInstances", "ec2:StopInstances", "ec2:ModifyInstanceAttribute",
                   "ec2:AuthorizeSecurityGroupEgress", "ec2:RevokeSecurityGroupEgress", "ec2:DeleteSecurityGroup"):
        assert [s["Condition"] for s in _granting(action)] == [
            {"StringEquals": {"aws:ResourceTag/Project": "solace-staging"}}], action
    assert _granting("ec2:AuthorizeSecurityGroupIngress") == []   # W3 has no inbound port; WS-03.11 adds it

def test_tags_can_be_added_only_at_creation_or_on_a_tagged_resource():
    # otherwise the deployer could tag any instance as solace-staging and then manage it
    conditions = [s["Condition"]["StringEquals"] for s in _granting("ec2:CreateTags")]
    assert conditions and all(
        c.get("aws:ResourceTag/Project") == "solace-staging"
        or (set(c["ec2:CreateAction"]) == {"RunInstances", "CreateSecurityGroup"}
            and c["aws:RequestTag/Project"] == "solace-staging") for c in conditions)
    assert any("ec2:CreateAction" in c for c in conditions)

def test_ssm_reaches_only_the_tagged_host_through_two_documents():
    for action in ("ssm:StartSession", "ssm:SendCommand"):
        (host,) = _grants(action, EC2 + "instance/i-1")
        assert host["Condition"]["StringEquals"] == {"ssm:resourceTag/Project": "solace-staging"}
    documents = {a: {r for s in _granting(a) for r in _list(s["Resource"]) if ":document/" in r}
                 for a in ("ssm:StartSession", "ssm:SendCommand", "ssm:GetDocument")}
    session = {f"arn:aws:ssm:us-east-1:{ACCOUNT}:document/SSM-SessionManagerRunShell"}
    assert documents == {"ssm:StartSession": session, "ssm:GetDocument": session,
                         "ssm:SendCommand": {"arn:aws:ssm:us-east-1::document/AWS-RunShellScript"}}
    for action in ("ssm:TerminateSession", "ssm:ResumeSession"):
        (own,) = _granting(action)
        assert _list(own["Resource"]) == [f"arn:aws:ssm:us-east-1:{ACCOUNT}:session/${{aws:username}}-*"]

# --- the instance role -----------------------------------------------------------------------------

def test_instance_role_invokes_only_the_chosen_bedrock_models(cfn_template):
    pol = cfn_template["Resources"]["BedrockInvokePolicy"]
    assert pol["Type"] == "AWS::IAM::RolePolicy" and pol["Condition"] == "HasBedrockModels"
    # true only once the operator passes ARNs; inverted, the policy would exist without a resource and never with one
    assert cfn_template["Conditions"] == {"HasBedrockModels": {"Fn::Not": [
        {"Fn::Equals": [{"Fn::Join": ["", {"Ref": "BedrockInvokeResourceArns"}]}, ""]}]}}
    (stmt,) = pol["Properties"]["PolicyDocument"]["Statement"]
    assert sorted(_acts(stmt)) == ["bedrock:InvokeModel", "bedrock:InvokeModelWithResponseStream"]
    assert stmt["Resource"] == {"Ref": "BedrockInvokeResourceArns"}
    param = cfn_template["Parameters"]["BedrockInvokeResourceArns"]
    assert param["Type"] == "CommaDelimitedList" and param.get("Default", "") == ""
    others = [a for s in _role_statements(cfn_template) if s is not stmt for a in _acts(s) if a.startswith("bedrock:")]
    assert others == []

@pytest.mark.parametrize("value,ok", [
    ("", True),
    ("arn:aws:bedrock:us-east-1::foundation-model/vendor.synthetic-v1:0", True),
    (f"arn:aws:bedrock:us-east-1:{ACCOUNT}:inference-profile/us.vendor.synthetic-v1:0", True),
    ("*", False), ("arn:aws:bedrock:*::foundation-model/*", False), ("arn:aws:s3:::other", False)])
def test_a_wildcard_model_arn_is_refused_at_deploy(cfn_template, value, ok):
    # CloudFormation checks AllowedPattern against every entry of a CommaDelimitedList
    pattern = cfn_template["Parameters"]["BedrockInvokeResourceArns"]["AllowedPattern"]
    assert bool(re.fullmatch(pattern, value)) is ok

def test_instance_role_has_no_secret_store_or_ses_access(cfn_template):
    acts = [a for s in _role_statements(cfn_template) for a in _acts(s)]
    assert [a for a in acts if a.split(":")[0] in ("secretsmanager", "ses") or "Parameter" in a] == []
    managed = cfn_template["Resources"]["InstanceRole"]["Properties"]["ManagedPolicyArns"]
    assert [m for m in managed if "SecretsManager" in str(m) or "SES" in str(m)] == []

def test_instance_role_holds_nothing_beyond_ssm_core_and_the_checked_policies(cfn_template):
    # every container reaches this role (hop limit 2), so no other route may add to it
    res = cfn_template["Resources"]
    role = res["InstanceRole"]["Properties"]
    assert role["ManagedPolicyArns"] == [SSM_CORE] and "Policies" not in role
    assert role["AssumeRolePolicyDocument"]["Statement"] == [
        {"Effect": "Allow", "Principal": {"Service": "ec2.amazonaws.com"}, "Action": "sts:AssumeRole"}]
    assert {n: r["Type"] for n, r in res.items() if r["Type"].startswith("AWS::IAM::")} == {
        "InstanceRole": "AWS::IAM::Role", "InstanceProfile": "AWS::IAM::InstanceProfile",
        "BedrockInvokePolicy": "AWS::IAM::RolePolicy", "ArtifactAccessPolicy": "AWS::IAM::RolePolicy",
        "NoParameterStorePolicy": "AWS::IAM::RolePolicy"}
    assert res["InstanceProfile"]["Properties"]["Roles"] == [{"Ref": "InstanceRole"}]
    assert res["Instance"]["Properties"]["IamInstanceProfile"] == {"Ref": "InstanceProfile"}
    statements = _role_statements(cfn_template)
    assert all("NotAction" not in s and "NotResource" not in s for s in statements)
    assert {a for s in statements if s["Effect"] == "Allow" for a in _acts(s)} == {
        "bedrock:InvokeModel", "bedrock:InvokeModelWithResponseStream", "s3:GetObject", "s3:PutObject", "s3:PutObjectAcl"}

def test_instance_role_is_denied_this_accounts_parameters(cfn_template):
    # AmazonSSMManagedInstanceCore allows ssm:GetParameter(s) on "*"; only a deny keeps D-07's "no Parameter Store" true
    (deny,) = (s for s in _role_statements(cfn_template) if s["Effect"] == "Deny")
    assert _acts(deny) == ["ssm:*"]
    assert deny["Resource"] == {"Fn::Sub": "arn:${AWS::Partition}:ssm:*:${AWS::AccountId}:parameter/*"}

def test_containers_reach_the_role_through_imdsv2_only(cfn_template):
    md = cfn_template["Resources"]["Instance"]["Properties"]["MetadataOptions"]
    assert md == {"HttpEndpoint": "enabled", "HttpTokens": "required", "HttpPutResponseHopLimit": 2}

def test_artifact_bucket_is_private_and_the_host_writes_only_gate_results(cfn_template):
    b = cfn_template["Resources"]["ArtifactBucket"]["Properties"]
    assert set(b["PublicAccessBlockConfiguration"]) == {"BlockPublicAcls", "BlockPublicPolicy", "IgnorePublicAcls",
                                                        "RestrictPublicBuckets"}
    assert all(b["PublicAccessBlockConfiguration"].values()) and b["VersioningConfiguration"]["Status"] == "Enabled"
    stmts = _role_statements(cfn_template)
    gets = [json.dumps(s["Resource"]) for s in stmts if "s3:GetObject" in _acts(s)]
    assert gets == [json.dumps({"Fn::Sub": "${ArtifactBucket.Arn}/artifacts/*"})]
    puts = [json.dumps(s["Resource"]) for s in stmts if "s3:PutObject" in _acts(s)]
    assert puts and all("artifacts/" not in r and "gate/*/" in r for r in puts)
    assert any("gate/*/results/*" in r for r in puts) and any("gate/*/ssm-output/*" in r for r in puts)
    # the SSM agent uploads command output with a canned ACL, which S3 refuses without s3:PutObjectAcl
    acls = [s["Resource"] for s in stmts if "s3:PutObjectAcl" in _acts(s)]
    assert acls == [{"Fn::Sub": "${ArtifactBucket.Arn}/gate/*/ssm-output/*"}]
    assert {a for s in stmts for a in _acts(s) if a.startswith("s3:")} == {"s3:GetObject", "s3:PutObject",
                                                                          "s3:PutObjectAcl"}

def test_artifact_bucket_is_encrypted_expires_and_refuses_plain_http(cfn_template):
    res = cfn_template["Resources"]
    b = res["ArtifactBucket"]["Properties"]
    (rule,) = b["BucketEncryption"]["ServerSideEncryptionConfiguration"]
    assert rule["ServerSideEncryptionByDefault"] == {"SSEAlgorithm": "aws:kms"}   # no key id: the AWS-managed aws/s3 key
    (expiry,) = b["LifecycleConfiguration"]["Rules"]
    assert expiry["Status"] == "Enabled" and "Prefix" not in expiry
    assert expiry["ExpirationInDays"] == 14 and expiry["NoncurrentVersionExpiration"]["NoncurrentDays"] == 14
    (policy,) = (r for r in res.values() if r["Type"] == "AWS::S3::BucketPolicy")
    (deny,) = policy["Properties"]["PolicyDocument"]["Statement"]
    assert (deny["Effect"], deny["Principal"], _acts(deny)) == ("Deny", "*", ["s3:*"])
    assert str(deny["Condition"]["Bool"]["aws:SecureTransport"]).lower() == "false"
    assert deny["Resource"] == [{"Fn::GetAtt": "ArtifactBucket.Arn"}, {"Fn::Sub": "${ArtifactBucket.Arn}/*"}]

# --- the host --------------------------------------------------------------------------------------

def test_host_mounts_a_root_only_secrets_tmpfs_and_no_env_prod(cfn_template):
    user_data = _user_data(cfn_template)
    (line,) = re.findall(r"tmpfs /run/secrets tmpfs (\S+) 0 0", user_data)
    assert sorted(line.split(",")) == sorted("size=16m,mode=0700,uid=0,gid=0,nosuid,nodev,noexec".split(","))
    # /run is itself an empty tmpfs at first boot, so the mount point has to be made before the mount
    assert user_data.index("mkdir -p /run/secrets") < user_data.index("mount /run/secrets")
    assert ".env.prod" not in user_data and "@github.com" not in user_data and "token" not in user_data.lower()
    assert "infrastructure/aws-staging/DEPLOY.md" in user_data

def test_host_provides_the_release_gate_tools_and_outputs(cfn_template):
    user_data = _user_data(cfn_template)
    installed = {p for line in re.findall(r"dnf install -y (.+)", user_data) for p in line.split()}
    assert {"docker", "python3.12", "awscli-2", "unzip"} <= installed
    assert "docker compose version" in user_data
    assert "UvSha256" in user_data and "sha256sum -c" in user_data
    assert cfn_template["Parameters"]["UvVersion"]["Default"] == "0.8.2"
    assert {"InstanceId", "ArtifactBucketName"} <= set(cfn_template["Outputs"])
    assert cfn_template["Outputs"]["ArtifactBucketName"]["Value"] == {"Ref": "ArtifactBucket"}

# from each release's published checksum file on github.com, read 2026-12-23 (sources in the WS-03.20 report)
RELEASES = {
    "Uv": ("0.8.2", "6dcb28a541868a455aefb2e8d4a1283dd6bf888605a2db710f0530cec888b0ad"),
    "DockerCompose": ("v5.8.1", "cf2713394ca63900da5d00e0be12045634cea93a504e1ab2f2ae24eed7f2d359"),
    "DockerBuildx": ("v0.39.1", "903090816da68f8bc1a2ff5346dd163a5adacfce4548d003c75df42cd47a9bf4"),
}

@pytest.mark.parametrize("tool", sorted(RELEASES))
def test_every_downloaded_tool_is_pinned_by_version_and_checksum(cfn_template, tool):
    params = cfn_template["Parameters"]
    assert (params[f"{tool}Version"]["Default"], params[f"{tool}Sha256"]["Default"]) == RELEASES[tool]
    # both values reach a root shell through Fn::Sub: only a plain version and a plain digest may pass
    for bad in ("1.0.0; id", "$(id)", "latest", ""):
        assert not re.fullmatch(params[f"{tool}Version"]["AllowedPattern"], bad)
    assert params[f"{tool}Sha256"]["AllowedPattern"] == "^[0-9a-f]{64}$"

def test_no_download_skips_the_checksum(cfn_template):
    user_data = _user_data(cfn_template)
    urls = re.findall(r"https://\S+", user_data)
    fetched = re.findall(r'^fetch "(https://[^"]+)" "\$\{(\w+)Sha256\}"', user_data, re.M)
    assert sorted(t for _, t in fetched) == sorted(RELEASES) and len(urls) == len(fetched)
    assert all(f"${{{t}Version}}" in url for url, t in fetched)
    (body,) = re.findall(r"^fetch\(\) \{\n(.*?)^\}", user_data, re.M | re.S)
    assert body.index("curl ") < body.index("sha256sum -c") and "|| true" not in body
    assert user_data.count("curl ") == 1 and "wget" not in user_data
    assert user_data.startswith("#!/bin/bash\nset -euxo pipefail\n")
    assert user_data.rstrip().endswith("touch /opt/solace-staging-ready")

@pytest.mark.parametrize("name", ["solace-staging.yaml", "solace-staging-deployer-policy.json"])
def test_no_dashes_that_aws_descriptions_refuse(name):
    assert (AWS_DIR / name).read_text(encoding="utf-8").isascii()

def test_cfn_lint_reports_nothing():
    # the installed cfn-lint has no ``python -m cfnlint``; warnings also give a nonzero exit code
    code = "import sys; from cfnlint.runner import main; sys.argv = ['cfn-lint', sys.argv[1]]; main()"
    out = subprocess.run([sys.executable, "-c", code, str(TEMPLATE)], capture_output=True, text=True,  # noqa: S603
                         timeout=300, check=False)
    assert out.returncode == 0, out.stdout + out.stderr

# --- containers get no other AWS credentials (handed over by WS-03.19) --------------------------------

def _aws_credential_routes(config):
    """Every way a rendered compose config hands a container an AWS credentials file (names and paths only)."""
    found = []
    for name, svc in config.get("services", {}).items():
        env = svc.get("environment") or {}
        found += [f"{name}: {k}" for k in sorted(CREDENTIAL_FILE_NAMES) if k in env]
        mounts = [str(v.get(k) or "") for v in svc.get("volumes") or [] for k in ("source", "target")]
        mounts += [str(s.get("target") or "") for k in ("secrets", "configs") for s in svc.get(k) or []]
        found += [f"{name}: {m}" for m in mounts if ".aws" in m]
    for kind in ("secrets", "configs"):
        found += [f"{kind}.{name}" for name, d in (config.get(kind) or {}).items() if ".aws" in str(d.get("file") or "")]
    return found

@pytest.mark.parametrize("profile,environment", [("dev", "development"), ("strict", "staging"), ("strict", "production")])
def test_no_container_is_given_an_aws_credentials_file(render, profile, environment):
    config = render(profile, environment=environment, profiles=("*",),
                    overrides={n: "/synthetic/.aws/credentials" for n in CREDENTIAL_FILE_NAMES}).config
    assert len(config["services"]) > 10 and _aws_credential_routes(config) == []

def test_the_credentials_file_check_sees_every_route():
    config = {"services": {"a": {"environment": {"AWS_CONFIG_FILE": "/x"}},
                           "b": {"volumes": [{"type": "bind", "source": "/root/.aws", "target": "/creds"}]},
                           "c": {"secrets": [{"source": "s", "target": "/home/app/.aws/credentials"}]}},
              "secrets": {"s": {"file": "/root/.aws/credentials"}}}
    assert _aws_credential_routes(config) == ["a: AWS_CONFIG_FILE", "b: /root/.aws", "c: /home/app/.aws/credentials",
                                              "secrets.s"]

# --- the runbook -----------------------------------------------------------------------------------

def test_deploy_doc_records_the_simulation_and_the_owner_actions():
    for text in ("2026-10-19", "simulate-principal-policy", "local Docker", "list-foundation-models",
                 "list-inference-profiles", "AWS Artifact", "SES", "DKIM", "AWS-RunShellScript", "gate/<tree>/"):
        assert text in DEPLOY, text

def test_deploy_doc_records_the_baa_as_done():
    # X-02: the owner confirmed it on 2026-11-02; the runbook must not list it as an open action
    assert re.search(r"BAA[^\n]*\n?[^\n]*2026-11-02", DEPLOY)
    assert "until the HIPAA BAA is signed" not in DEPLOY + TEMPLATE.read_text(encoding="utf-8")

def test_deploy_doc_puts_the_boundary_first_and_revokes_the_roles_too():
    grant, revoke = DEPLOY.split("### 0.1", 1)[1].split("### 0.2", 1)[0], DEPLOY.split("## 8.", 1)[1]
    names = re.findall(r"create-policy\s.*?--policy-name (\S+)", grant, re.S)
    assert names == ["solace-staging-boundary", "SolaceStagingRolesForMedCodexLocal", "SolaceStagingDeployerForMedCodexLocal"]
    attached = {n for n in names if re.search(rf"attach-user-policy[^`]*?policy/{n}\b", grant)}
    assert attached == set(names[1:])                        # a boundary only limits; attached it would grant
    # PassRole cannot check for a boundary, so an older role has to be found before the grant exists
    assert grant.index("aws iam list-roles") < grant.index("aws iam attach-user-policy")
    for name in names[1:]:
        assert name in revoke, name
    # a role outlives the detached policy and whoever it trusts can still assume it
    assert revoke.index("aws iam detach-user-policy") < revoke.index("aws iam list-roles") < revoke.index("aws iam delete-role ")
    assert "assume" in grant and "iam:PermissionsBoundary" in DEPLOY.split("### 0.2", 1)[1].split("### 0.3", 1)[0]

def _role(path, name):
    return {"RoleName": name, "Path": path, "Arn": f"arn:aws:iam::{ACCOUNT}:role{path}{name}"}

def test_every_role_listing_shows_every_role_the_grant_covers():
    # a role ARN holds the path, so /solace-staging-x/support-helper is in the grant under a name that does not show it
    roles = [_role("/", "solace-staging-role"), _role("/solace-staging-x/", "support-helper"),
             _role("/solace-staging-x/deeper/", "BackupHelper"), _role("/solace-staging-x/", "solace-staging-two"),
             _role("/", "support-helper-2"), _role("/service-role/", "solace-staging-other"),
             _role("/", "my-solace-staging-role")]
    covered = [r["RoleName"] for r in roles if _grants("iam:CreateRole", r["Arn"])]
    assert covered == ["solace-staging-role", "support-helper", "BackupHelper", "solace-staging-two"]
    for section in (DEPLOY.split("### 0.1", 1)[1].split("### 0.2", 1)[0], DEPLOY.split("## 8.", 1)[1]):
        assert section.count("aws iam list-roles") == 1
    commands = re.findall(r"^aws iam list-roles\b(?:.*\\\n)*.*", DEPLOY, re.M)
    assert len(commands) == DEPLOY.count("list-roles") == 2
    for command in commands:
        query = re.search(r'--query "([^"]+)"', command)
        assert query and "--path-prefix" not in command, command
        assert jmespath.search(query[1], {"Roles": roles}) == covered, query[1]

def _revocation():
    return DEPLOY.split("## 8.", 1)[1].split("To revoke the deployer grant", 1)[1]

def _commands(service_operation, text):
    """Every use of ``aws <service> <operation>`` in ``text``, continuation lines included."""
    return re.findall(rf"^.*\baws {service_operation}\b(?:.*\\\n)*.*", text, re.M)

def test_leaked_access_keys_are_switched_off_before_the_grant_is_revoked():
    # detaching the policies does not stop a leaked key: it works again as soon as they are attached
    revoke = _revocation()
    (listing,), (off,) = _commands("iam list-access-keys", revoke), _commands("iam update-access-key", revoke)
    assert "--user-name MedCodex-Local" in listing and "--user-name MedCodex-Local" in off
    assert '--access-key-id "$KEY_ID"' in off and "--status Inactive" in off
    assert revoke.index(listing) < revoke.index(off) < revoke.index("aws iam detach-user-policy")

def test_the_revocation_shows_the_policy_and_encryption_of_every_staging_bucket(cfn_template):
    # the deployer may write both on any solace-staging-* bucket, and the template keeps the bucket and its policy
    revoke = _revocation()
    (block,) = (b for b in re.findall(r"^```bash\n(.*?)^```$", revoke, re.M | re.S) if "list-buckets" in b)
    (listing,) = _commands("s3api list-buckets", block)
    names = ["solace-staging-artifactbucket-abc", "solace-staging-x", "solace-staging", "my-solace-staging-x", "medcodex-data"]
    covered = [n for n in names if _grants("s3:PutBucketPolicy", f"arn:aws:s3:::{n}")]
    query = re.search(r'--query "([^"]+)"', listing)[1]
    assert jmespath.search(query, {"Buckets": [{"Name": n} for n in names]}) == covered == names[:2]
    # run the block: `aws` lists the two buckets and fails on the rest, as get-bucket-policy does on a bucket without one
    stub = 'aws() { echo "$*" >&2; [ "$2" = list-buckets ] && echo "' + "\t".join(covered) + '"; }\nADMIN=admin\n'
    calls = subprocess.run(["bash", "-c", stub + block], capture_output=True, text=True, timeout=30).stderr.splitlines()
    for operation in ("get-bucket-policy", "get-bucket-encryption"):
        seen = [re.search(r"--bucket (\S+)", c)[1] for c in calls if c.startswith(f"s3api {operation} ")]
        assert seen == covered, operation
    assert all("--profile admin" in c for c in calls)
    # after the detach, or the holder of the keys could write a policy behind the check
    assert revoke.index("aws iam detach-user-policy") < revoke.index("aws s3api list-buckets")
    # the expected result is what the template creates, and what differs is cut off
    res = cfn_template["Resources"]
    (deny,) = res["ArtifactBucketPolicy"]["Properties"]["PolicyDocument"]["Statement"]
    (rule,) = res["ArtifactBucket"]["Properties"]["BucketEncryption"]["ServerSideEncryptionConfiguration"]
    expected = revoke.split(block, 1)[1].split("```bash", 1)[0]
    for text in (deny["Sid"], rule["ServerSideEncryptionByDefault"]["SSEAlgorithm"], "KMSMasterKeyID", "new stack"):
        assert text in expected, text
    assert revoke.index("get-bucket-encryption") < revoke.index("aws s3api delete-bucket-policy")

def test_the_revocation_looks_for_everything_the_deployer_can_create():
    # each thing outlives the grant: the revocation lists it, or says that it gives nobody access
    looks_for = {"iam:CreateRole": "aws iam list-roles", "s3:CreateBucket": "aws s3api list-buckets",
                 "ec2:RunInstances": "aws ec2 describe-instances"}
    harmless = {"cloudformation:CreateStack": "stacks", "cloudformation:CreateChangeSet": "stacks",
                "ec2:CreateSecurityGroup": "security groups", "budgets:CreateBudget": "budgets",
                "iam:CreateInstanceProfile": "instance profiles", "ses:CreateEmailIdentity": "SES identities"}
    only_attributes = {"ec2:CreateTags"}
    creates = {a for a in _policy_actions() if re.search(r":(Create|Run)", a)}
    assert creates == set(looks_for) | set(harmless) | only_attributes
    revoke = _revocation()
    for command in looks_for.values():
        assert revoke.index("aws iam detach-user-policy") < revoke.index(command), command
    (nobody,) = re.findall(r"^Also left can be (.*?)\. They give nobody\s+access", revoke, re.M | re.S)
    for text in harmless.values():
        assert text in nobody, text
    # the deployer may delete the Project tag, so a search by tag would miss an instance
    (instances,) = _commands("ec2 describe-instances", revoke)
    assert _granting("ec2:DeleteTags") and "tag:" not in instances and "--region us-east-1" in instances
