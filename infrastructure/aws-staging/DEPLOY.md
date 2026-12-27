# Solace-AI AWS Staging Deploy Runbook

The AWS-specific wrapper around `docs/STAGING-BRINGUP.md`. It creates the staging host
with CloudFormation, then runs the documented bring-up on it over SSM. Ephemeral and
cost-capped; **synthetic data only** until the go-live gate (D-31) is recorded as passed.

Artifacts in this folder:
- `solace-staging.yaml` -- the CloudFormation template (cfn-lint clean).
- `solace-staging-deployer-policy.json` and `solace-staging-deployer-host-policy.json` -- the deployer IAM
  policies (section 0 attaches them, with the role policy and the permissions boundary that section 0.1 creates).
- `guard/solace-staging.guard` -- the cfn-guard rules for the template (encrypted disks, only ports 80 and 443,
  private and versioned buckets, rotating keys).
- `AWS-STAGING-IAM-SETUP.pdf` -- the older grant guide. Section 0 replaces it: do not attach the
  AWS-managed policies it lists.

Account `253025918446`, region `us-east-1`. All resources are named/tagged `solace-staging`.

---

## 0. Prerequisite: AWS access

Nothing below has been run yet: these are owner steps. Until the policies are attached and the check in
0.2 passes, every real-infra test runs on local Docker. Until the stack exists too, the backups and the restore drill use
the local encrypted-volume target, and the drill report says so.

### 0.1 The deployer grant (owner, admin credentials)

The deployer is the existing IAM user `MedCodex-Local` (CLI profiles `default` and `medcodex-local`).
It needs three customer managed policies: `solace-staging-deployer-policy.json`,
`solace-staging-deployer-host-policy.json` (address, DNS, data volume, backup bucket and key, alarms), and the role
policy below (together they exceed the 6,144 characters one policy may hold). They are managed policies because inline
user policies are capped at 2,048 characters. No AWS-managed policy is needed beside them.

A fourth policy, `solace-staging-boundary`, is a permissions boundary. It is never attached to a user and
grants nothing: it is the most that a `solace-staging-*` role may ever hold. Without it the user could
create a role that trusts the user itself, give it every permission and assume it directly, with no
instance involved. The user cannot change or remove the boundary, so create and edit it only with admin
credentials.

Run the steps in this order, from this folder.

**Step 1: look for older roles.** This must print nothing. The grant cannot check `iam:PassRole` for a
boundary, so a `solace-staging-*` role from before would escape it: delete it first (section 8 has the loop).
The search is on the ARN, as the grant is: a role with the path `/solace-staging-x/` is covered by the grant
whatever its name is, so a search by name would miss it.

```bash
ADMIN=your-admin-profile
aws iam list-roles --profile "$ADMIN" --output text \
  --query "Roles[?contains(Arn, ':role/solace-staging-')].RoleName"
```

**Step 2: create the boundary.** It holds the actions of `AmazonSSMManagedInstanceCore` except reading
parameters (D-07), Bedrock invoke, the objects of this account's `solace-staging-*` buckets with their key, the list
of those objects, and metrics in the namespace `SolaceStaging`. It cuts off whatever it does not name, without an error
in CloudFormation, so a new permission of the host role needs a new version of it first. Its two `Deny` statements keep the
backups: no role may delete one or change its lock, and only a role that runs on an EC2 instance may touch the backup bucket
at all. They have to be a `Deny`: what a bucket policy gives to a role session is not cut off by a mere omission here.

```bash
cat >/tmp/solace-staging-boundary.json <<'JSON'
{
  "Version": "2012-10-17",
  "Statement": [
    {
      "Sid": "SsmCore",
      "Effect": "Allow",
      "Action": [
        "ssm:DescribeAssociation",
        "ssm:GetDeployablePatchSnapshotForInstance",
        "ssm:GetDocument",
        "ssm:DescribeDocument",
        "ssm:GetManifest",
        "ssm:ListAssociations",
        "ssm:ListInstanceAssociations",
        "ssm:PutInventory",
        "ssm:PutComplianceItems",
        "ssm:PutConfigurePackageResult",
        "ssm:UpdateAssociationStatus",
        "ssm:UpdateInstanceAssociationStatus",
        "ssm:UpdateInstanceInformation",
        "ssmmessages:CreateControlChannel",
        "ssmmessages:CreateDataChannel",
        "ssmmessages:OpenControlChannel",
        "ssmmessages:OpenDataChannel",
        "ec2messages:AcknowledgeMessage",
        "ec2messages:DeleteMessage",
        "ec2messages:FailMessage",
        "ec2messages:GetEndpoint",
        "ec2messages:GetMessages",
        "ec2messages:SendReply"
      ],
      "Resource": "*"
    },
    {
      "Sid": "BedrockInvoke",
      "Effect": "Allow",
      "Action": [
        "bedrock:InvokeModel",
        "bedrock:InvokeModelWithResponseStream"
      ],
      "Resource": [
        "arn:aws:bedrock:*::foundation-model/*",
        "arn:aws:bedrock:*:253025918446:inference-profile/*",
        "arn:aws:bedrock:*:253025918446:application-inference-profile/*"
      ]
    },
    {
      "Sid": "ArtifactObjects",
      "Effect": "Allow",
      "Action": [
        "s3:GetObject",
        "s3:PutObject",
        "s3:PutObjectAcl"
      ],
      "Resource": "arn:aws:s3:::solace-staging-*/*",
      "Condition": {
        "StringEquals": {
          "aws:ResourceAccount": "253025918446"
        }
      }
    },
    {
      "Sid": "BucketKeyThroughS3",
      "Effect": "Allow",
      "Action": [
        "kms:Decrypt",
        "kms:GenerateDataKey"
      ],
      "Resource": "arn:aws:kms:us-east-1:253025918446:key/*",
      "Condition": {
        "StringEquals": {
          "kms:ViaService": "s3.us-east-1.amazonaws.com"
        }
      }
    },
    {
      "Sid": "BackupBucketList",
      "Effect": "Allow",
      "Action": "s3:ListBucket",
      "Resource": "arn:aws:s3:::solace-staging-*",
      "Condition": {
        "StringEquals": {
          "aws:ResourceAccount": "253025918446"
        }
      }
    },
    {
      "Sid": "HostMetrics",
      "Effect": "Allow",
      "Action": "cloudwatch:PutMetricData",
      "Resource": "*",
      "Condition": {
        "StringEquals": {
          "cloudwatch:namespace": "SolaceStaging"
        }
      }
    },
    {
      "Sid": "BackupsStay",
      "Effect": "Deny",
      "Action": [
        "s3:BypassGovernanceRetention",
        "s3:DeleteObject",
        "s3:DeleteObjectVersion",
        "s3:PutObjectLegalHold",
        "s3:PutObjectRetention"
      ],
      "Resource": "arn:aws:s3:::solace-staging-*backupbucket-*/*"
    },
    {
      "Sid": "BackupsOnlyFromAnInstance",
      "Effect": "Deny",
      "Action": "s3:*",
      "Resource": [
        "arn:aws:s3:::solace-staging-*backupbucket-*",
        "arn:aws:s3:::solace-staging-*backupbucket-*/*"
      ],
      "Condition": {
        "Null": {
          "ec2:SourceInstanceARN": "true"
        }
      }
    }
  ]
}
JSON
aws iam create-policy \
  --policy-name solace-staging-boundary \
  --policy-document file:///tmp/solace-staging-boundary.json --profile "$ADMIN"
```

**Step 3: create and attach the role policy.** Every action that can give a role permissions requires the
boundary.

```bash
cat >/tmp/solace-staging-roles.json <<'JSON'
{
  "Version": "2012-10-17",
  "Statement": [
    {
      "Sid": "SolaceStagingBoundedRoles",
      "Effect": "Allow",
      "Action": [
        "iam:CreateRole",
        "iam:PutRolePolicy"
      ],
      "Resource": "arn:aws:iam::253025918446:role/solace-staging-*",
      "Condition": {
        "StringEquals": {
          "iam:PermissionsBoundary": "arn:aws:iam::253025918446:policy/solace-staging-boundary"
        }
      }
    },
    {
      "Sid": "SolaceStagingAttachSsmCoreOnly",
      "Effect": "Allow",
      "Action": "iam:AttachRolePolicy",
      "Resource": "arn:aws:iam::253025918446:role/solace-staging-*",
      "Condition": {
        "StringEquals": {
          "iam:PolicyARN": "arn:aws:iam::aws:policy/AmazonSSMManagedInstanceCore",
          "iam:PermissionsBoundary": "arn:aws:iam::253025918446:policy/solace-staging-boundary"
        }
      }
    },
    {
      "Sid": "SolaceStagingInstanceProfile",
      "Effect": "Allow",
      "Action": [
        "iam:DeleteRole",
        "iam:GetRole",
        "iam:TagRole",
        "iam:DeleteRolePolicy",
        "iam:GetRolePolicy",
        "iam:ListRolePolicies",
        "iam:ListAttachedRolePolicies",
        "iam:CreateInstanceProfile",
        "iam:DeleteInstanceProfile",
        "iam:GetInstanceProfile",
        "iam:AddRoleToInstanceProfile",
        "iam:RemoveRoleFromInstanceProfile",
        "iam:DetachRolePolicy",
        "iam:UntagRole"
      ],
      "Resource": [
        "arn:aws:iam::253025918446:role/solace-staging-*",
        "arn:aws:iam::253025918446:instance-profile/solace-staging-*"
      ]
    },
    {
      "Sid": "SolaceStagingPassRoleToEc2",
      "Effect": "Allow",
      "Action": "iam:PassRole",
      "Resource": "arn:aws:iam::253025918446:role/solace-staging-*",
      "Condition": {
        "StringEquals": {
          "iam:PassedToService": "ec2.amazonaws.com"
        }
      }
    }
  ]
}
JSON
aws iam create-policy \
  --policy-name SolaceStagingRolesForMedCodexLocal \
  --policy-document file:///tmp/solace-staging-roles.json --profile "$ADMIN"
aws iam attach-user-policy --user-name MedCodex-Local \
  --policy-arn arn:aws:iam::253025918446:policy/SolaceStagingRolesForMedCodexLocal \
  --profile "$ADMIN"
```

**Step 4: create and attach the deployer policy.**

```bash
aws iam create-policy \
  --policy-name SolaceStagingDeployerForMedCodexLocal \
  --policy-document file://solace-staging-deployer-policy.json --profile "$ADMIN"
aws iam attach-user-policy --user-name MedCodex-Local \
  --policy-arn arn:aws:iam::253025918446:policy/SolaceStagingDeployerForMedCodexLocal \
  --profile "$ADMIN"
```

**Step 5: create and attach the host policy.** It may change A records in one hosted zone only, and its file names none
(`HOSTEDZONEIDNOTSET` matches no zone). Set `ZONE_ID` to the Route 53 zone of the domain. Leave it as it is when the DNS
is somewhere else: then the stack makes no record.

```bash
ZONE_ID=HOSTEDZONEIDNOTSET
sed "s/HOSTEDZONEIDNOTSET/$ZONE_ID/" solace-staging-deployer-host-policy.json >/tmp/solace-staging-deployer-host-policy.json
aws iam create-policy \
  --policy-name SolaceStagingHostForMedCodexLocal \
  --policy-document file:///tmp/solace-staging-deployer-host-policy.json --profile "$ADMIN"
aws iam attach-user-policy --user-name MedCodex-Local \
  --policy-arn arn:aws:iam::253025918446:policy/SolaceStagingHostForMedCodexLocal \
  --profile "$ADMIN"
```
After a change to any of the four documents, publish it with
`aws iam create-policy-version --set-as-default` (the host policy after the same `sed`).

What the grant still means: whoever holds the user's access keys controls the staging host and its bucket,
and can create `solace-staging-*` roles, up to the boundary, that anyone they choose may assume. They can also
let another account into a `solace-staging-*` bucket through its bucket policy. Such a role or bucket policy
keeps working after the policies are detached, so revoke with every step of section 8.

The keys give no right to change, disable or delete the backup key. The host policy denies them every read, change and
deletion of a backup, and the boundary denies the same to the roles that they create, except on an EC2 instance. What is left:

- **Code on an instance**, the host or another one that they start with such a role. It can read the backups, which are
  encrypted with `BACKUP_ENCRYPTION_KEY`, and write over them, but the locked version stays.
- **The settings of the backup bucket**, which CloudFormation sets with their rights. A bucket policy can let another account
  delete locked backups. Without the default lock, or with an expiry of one day, new backups vanish soon after they were written.

So the object lock protects against a stolen host role and against mistakes, not against somebody who holds these keys. After a leak,
check all of these settings (section 8).

The rights on KMS keys want the tag `Project` = `solace-staging`. The keys can put that tag on a key that has no `Project` tag, because AWS
cannot limit tagging to a new key. All that this opens is reading its policy and turning on its rotation.

### 0.2 Check the grant

The read-only IAM simulation of 2026-10-19 for `MedCodex-Local` allowed only `bedrock:InvokeModel`
and `bedrock:ListFoundationModels`. It implicitly denied `cloudformation:CreateStack` and
`DescribeStacks`, `ec2:RunInstances` and `DescribeInstances`, `ssm:StartSession`, `SendCommand` and
`GetParameter`, `iam:CreateRole` and `PassRole`, `s3:CreateBucket` and `PutObject`, `kms:CreateKey`,
and `ses:SendEmail` and `VerifyDomainIdentity`.

After attaching, repeat it. The statements are scoped by resource and tag, so a simulation without
them reports a denial that is not real:

```bash
PROFILE=medcodex-local
ACCT=253025918446
aws sts get-caller-identity --profile "$PROFILE"

# check ACTIONS RESOURCE_ARN [CONTEXT_KEY CONTEXT_VALUE]
check() {
  aws iam simulate-principal-policy --profile "$PROFILE" \
    --policy-source-arn "arn:aws:iam::$ACCT:user/MedCodex-Local" \
    --action-names $1 --resource-arns "$2" \
    ${3:+--context-entries "ContextKeyName=$3,ContextKeyValues=$4,ContextKeyType=string"} \
    --query "EvaluationResults[].[EvalActionName,EvalDecision]" --output text
}
# expected: allowed
check "cloudformation:CreateStack cloudformation:DescribeStacks" \
  "arn:aws:cloudformation:us-east-1:$ACCT:stack/solace-staging/check"
check ec2:RunInstances "arn:aws:ec2:us-east-1:$ACCT:instance/*" aws:RequestTag/Project solace-staging
check "ssm:StartSession ssm:SendCommand" "arn:aws:ec2:us-east-1:$ACCT:instance/i-check" \
  ssm:resourceTag/Project solace-staging
check ec2:RunInstances "arn:aws:ec2:us-east-1::image/ami-check" ec2:Owner amazon
check ec2:RunInstances "arn:aws:ec2:us-east-1:$ACCT:security-group/sg-check" aws:ResourceTag/Project solace-staging
check "iam:CreateRole iam:PutRolePolicy" "arn:aws:iam::$ACCT:role/solace-staging-role" \
  iam:PermissionsBoundary "arn:aws:iam::$ACCT:policy/solace-staging-boundary"
check iam:PassRole "arn:aws:iam::$ACCT:role/solace-staging-role" iam:PassedToService ec2.amazonaws.com
check s3:CreateBucket "arn:aws:s3:::solace-staging-check"
check ses:CreateEmailIdentity "arn:aws:ses:us-east-1:$ACCT:identity/check.example"
check "ec2:DescribeInstances ssm:DescribeInstanceInformation bedrock:ListInferenceProfiles" "*"
check ec2:AuthorizeSecurityGroupIngress "arn:aws:ec2:us-east-1:$ACCT:security-group/sg-check" aws:ResourceTag/Project solace-staging
check ec2:CreateVolume "arn:aws:ec2:us-east-1:$ACCT:volume/*" aws:RequestTag/Project solace-staging
check ec2:AllocateAddress "arn:aws:ec2:us-east-1:$ACCT:elastic-ip/*" aws:RequestTag/Project solace-staging
check kms:CreateKey "*" aws:RequestTag/Project solace-staging
check s3:PutBucketObjectLockConfiguration "arn:aws:s3:::solace-staging-check"
check sns:Subscribe "arn:aws:sns:us-east-1:$ACCT:solace-staging-check" sns:Protocol email
# expected: implicitDeny
check "iam:CreateRole iam:PutRolePolicy iam:AttachRolePolicy" "arn:aws:iam::$ACCT:role/solace-staging-role"
check "iam:PutRolePermissionsBoundary iam:DeleteRolePermissionsBoundary iam:UpdateAssumeRolePolicy" \
  "arn:aws:iam::$ACCT:role/solace-staging-role"
check iam:CreatePolicyVersion "arn:aws:iam::$ACCT:policy/solace-staging-boundary"
check ec2:RunInstances "arn:aws:ec2:us-east-1::image/ami-check" ec2:Owner "$ACCT"
check ec2:RunInstances "arn:aws:ec2:us-east-1:$ACCT:security-group/sg-other"
check ec2:TerminateInstances "arn:aws:ec2:us-east-1:$ACCT:instance/i-other"
check ssm:GetParameters "arn:aws:ssm:us-east-1:$ACCT:parameter/check"
check ec2:DeleteVolume "arn:aws:ec2:us-east-1:$ACCT:volume/vol-other"
check "kms:ScheduleKeyDeletion kms:DisableKey kms:PutKeyPolicy" "arn:aws:kms:us-east-1:$ACCT:key/check"
# expected: explicitDeny
check "s3:DeleteObjectVersion s3:BypassGovernanceRetention" "arn:aws:s3:::solace-staging-backupbucket-check/wal/check"
```

### 0.3 Owner actions before real-user traffic

- [x] The AWS BAA in AWS Artifact: the owner confirmed on 2026-11-02 that it is in place (X-02).
- [ ] Enable access to the Anthropic models in Amazon Bedrock, us-east-1.
- [ ] Choose the model with the check in 0.4 (X-08). While `BedrockInvokeResourceArns` is empty the host
      may invoke no model.
- [ ] Verify the SES domain identity: publish the DKIM records that `aws sesv2 create-email-identity`
      returns, then request SES production access (X-03).
- [ ] Create SES SMTP credentials for an IAM user that may only send mail. Never store its secret
      access key: derive the SMTP password from it once, then put the SMTP username and password into
      the environment's SOPS file. The instance role has no SES permission.

### 0.4 The model check

```bash
aws bedrock list-foundation-models --by-provider anthropic --region us-east-1 --profile "$PROFILE" \
  --query "modelSummaries[].[modelId,modelArn,modelLifecycle.status]" --output table
aws bedrock list-inference-profiles --region us-east-1 --profile "$PROFILE" \
  --query "inferenceProfileSummaries[].[inferenceProfileId,inferenceProfileArn]" --output table
# for an inference profile: the foundation-model ARN of every Region it routes to
aws bedrock get-inference-profile --inference-profile-identifier <PROFILE_ID> --region us-east-1 \
  --profile "$PROFILE" --query "models[].modelArn" --output text
```
The result sets two values, never a guess: `BEDROCK_MODEL_ID` (the model id or the inference-profile
id) and the stack parameter `BedrockInvokeResourceArns` (the foundation-model ARN, or the
inference-profile ARN plus every ARN of the last command). Wildcards are refused.

### 0.5 The release-gate path (WS-05.19, D-25)

- The preflight only reads: `DescribeStacks`, `DescribeInstanceInformation`, and the
  `iam:SimulatePrincipalPolicy` call that the user's existing IAM read-only access allows.
- The gate runs from a commit: the archive of that commit goes to `artifacts/<commit id>.zip` in the bucket of the
  `ArtifactBucketName` output. The host may read `artifacts/` but never write to it.
- The gate runs through `aws ssm send-command` with the `AWS-RunShellScript` document. Results come
  back from `gate/<commit id>/`: the host writes `gate/<commit id>/results/` and `gate/<commit id>/ssm-output/`.
  Everything in the bucket expires after 14 days, so copy what must be kept.
- What to record after a run, and what else has to be true before real users, is the readiness checklist
  [`docs/release/PRR.md`](../../docs/release/PRR.md).
- If the policies are still not attached at W5 entry, the gate stops for the owner. It never falls back
  to local Docker.

## 1. Pick a public subnet in the default VPC

```bash
VPC=vpc-07664ce966d106387
aws ec2 describe-subnets --profile "$PROFILE" --region us-east-1 \
  --filters "Name=vpc-id,Values=$VPC" "Name=map-public-ip-on-launch,Values=true" \
  --query "Subnets[].{Subnet:SubnetId,AZ:AvailabilityZone}" --output table
```
Pick any `SubnetId` from the list.

## 2. Create the stack

The `solace-staging-boundary` policy of section 0.1 must exist first: the template's role names it.

| Parameter | What to give |
|---|---|
| `OnCallEmail` | The mailbox that gets the host alarms. It has no default. |
| `DomainName` | The `DOMAIN` of the settings file (section 6.1). Leave it out when the DNS is not in Route 53. |
| `HostedZoneId` | The Route 53 public zone of that domain, the one of step 5 in section 0.1. Both or neither: with one of them alone no record is made. |
| `AllowedHttpCidr` | Leave it out. The default is everyone, because the certificate check comes from anywhere on port 80. |
| `DataVolumeSizeGb` | The size of the data volume, 100 by default. It can grow later, never shrink. |

```bash
aws cloudformation create-stack \
  --stack-name solace-staging \
  --template-body file://solace-staging.yaml \
  --capabilities CAPABILITY_NAMED_IAM \
  --parameters \
      ParameterKey=SubnetId,ParameterValue=<SUBNET_ID> \
      ParameterKey=InstanceType,ParameterValue=m5.xlarge \
      ParameterKey=EnvironmentName,ParameterValue=staging \
      ParameterKey=OnCallEmail,ParameterValue=<ON_CALL_EMAIL> \
      ParameterKey=DomainName,ParameterValue=<DOMAIN> \
      ParameterKey=HostedZoneId,ParameterValue=<HOSTED_ZONE_ID> \
  --tags Key=Project,Value=solace-staging \
  --profile "$PROFILE" --region us-east-1

# Wait until it is up, then read the outputs.
aws cloudformation wait stack-create-complete \
  --stack-name solace-staging --profile "$PROFILE" --region us-east-1
aws cloudformation describe-stacks --stack-name solace-staging \
  --profile "$PROFILE" --region us-east-1 \
  --query "Stacks[0].Outputs" --output table
```
`CAPABILITY_NAMED_IAM` is required because the template creates the named
`solace-staging-role` / `solace-staging-instance-profile`. Those names are fixed, so the account holds one
such stack at a time. Keep the stack name and the `Project` tag: the deployer policy matches on both.

Once section 0.4 has settled the model, add its ARNs (a comma inside a value is written `\,`):
`ParameterKey=BedrockInvokeResourceArns,ParameterValue="<ARN_1>\,<ARN_2>"`.

Then:

- **Alarms.** SNS sends one mail to `OnCallEmail`. Until somebody opens it and chooses "Confirm subscription", **no host alarm
  reaches anybody**. The link works for about two days; after that, subscribe the address again with `aws sns subscribe`. Check
  it: this must print an ARN, not `PendingConfirmation`.

  ```bash
  TOPIC=$(aws cloudformation describe-stacks --stack-name solace-staging --profile "$PROFILE" --region us-east-1 \
    --query "Stacks[0].Outputs[?OutputKey=='AlarmTopicArn'].OutputValue" --output text)
  aws sns list-subscriptions-by-topic --topic-arn "$TOPIC" --profile "$PROFILE" --region us-east-1 \
    --query "Subscriptions[].SubscriptionArn" --output text
  ```
  The memory and disk alarms count missing data as an alarm, so they fire while the host is being built, and whenever it is
  stopped or its CloudWatch agent is dead. **A mail goes out only when an alarm changes its state**, so one that never leaves
  `ALARM` stays silent for ever: do the alarm check of section 4.
- **DNS.** Without `HostedZoneId`, create four A records yourself, for the domain and for its names `api`, `auth` and `grafana`,
  to the address of the output `PublicIp`. It stays the same when the host stops, starts or is replaced. Caddy gets its
  certificates only after the records work.
- **When the stack fails** at `ElasticIpAssociation` and the message names a `network-interface`: AWS then also asks for the right on the
  interface of the host. The host policy leaves it out, because it would let the keys move the address onto any host of
  the account. The owner decides. After any failed creation the backup bucket and its key are left over (section 8).
- **When it fails** at `BackupKmsKey` and the message names `kms:EnableKeyRotation`: the right depends on the tag of the key, and AWS says that a
  tag can take up to five minutes to count. The owner takes the condition out of the statement `RotateKeys`, publishes the host
  policy, and puts it back when the stack exists.

### 2.1 Change the stack later

**Never update it without `PinnedAmiId`.** CloudFormation looks up the newest Amazon image at every update, also with
`UsePreviousValue=true`. A newer image replaces the host: the new one starts empty, and the update fails because the old
one still holds the data volume. So give the image of the running host, and look at the plan before it runs. `INSTANCE`
comes from section 4.

```bash
AMI=$(aws ec2 describe-instances --instance-ids "$INSTANCE" --profile "$PROFILE" --region us-east-1 \
  --query "Reservations[0].Instances[0].ImageId" --output text)
KEEP=$(aws cloudformation describe-stacks --stack-name solace-staging --profile "$PROFILE" --region us-east-1 \
  --query "Stacks[0].Parameters[?ParameterKey!='PinnedAmiId'].ParameterKey" --output text \
  | tr '\t' '\n' | sed 's/.*/ParameterKey=&,UsePreviousValue=true/')
CHANGE="change-$(date -u +%Y%m%d%H%M%S)"
aws cloudformation create-change-set --stack-name solace-staging --change-set-name "$CHANGE" \
  --template-body file://solace-staging.yaml --capabilities CAPABILITY_NAMED_IAM \
  --parameters $KEEP "ParameterKey=PinnedAmiId,ParameterValue=$AMI" --profile "$PROFILE" --region us-east-1
aws cloudformation wait change-set-create-complete --stack-name solace-staging --change-set-name "$CHANGE" \
  --profile "$PROFILE" --region us-east-1
aws cloudformation describe-change-set --stack-name solace-staging --change-set-name "$CHANGE" \
  --profile "$PROFILE" --region us-east-1 --output table \
  --query "Changes[].ResourceChange.[Action,LogicalResourceId,Replacement]"
```
To change a parameter, leave it out of `KEEP` and add it with its new value. **Stop when `Instance`, `DataVolume`, `BackupBucket`
or `BackupKmsKey` is listed with `Remove` or with the replacement `True`.** `Conditional` for `Instance` is fine only after a change of
the instance type or of the UserData, which stop and start the host; for the others stop too. Otherwise:

```bash
aws cloudformation execute-change-set --stack-name solace-staging --change-set-name "$CHANGE" \
  --profile "$PROFILE" --region us-east-1
```
- A larger `DataVolumeSizeGb` also needs `sudo xfs_growfs /var/lib/docker` on the host. AWS allows one change of a volume in some hours.
- UserData runs once, when the host is made. A change of it in the template does not reach a running host, but the update stops
  and starts the host, so its secrets are gone (section 6.5).
- **A new host on purpose** (a new image, another size of the root disk): with `COMPOSE_ENV_FILES` and `COMPOSE_FILE` set as in section
  6.5, make sure that `docker compose run --rm backup status` exits 0 and says `s3`, and stop the stack and the host as in section 8. Then detach the data volume, because CloudFormation attaches it to the new host before it
  lets the old one go: `aws ec2 detach-volume --volume-id "$VOLUME" --profile "$PROFILE" --region us-east-1`. Keep the `SubnetId`: in
  another zone the volume would be replaced by an empty one. The plan then shows `Instance` with `True` and `DataVolume` with
  `Conditional`. The new host gets the same address and mounts the volume as it is. Repeat the alarm check of section 4, because the
  alarms now watch another instance. Nobody has tried this on AWS yet, so practise it before real users come.

## 3. (Optional) cost-guardrail budget

```bash
cat >/tmp/solace-staging-budget.json <<'JSON'
{ "BudgetName": "solace-staging-monthly", "BudgetLimit": {"Amount":"50","Unit":"USD"},
  "TimeUnit": "MONTHLY", "BudgetType": "COST" }
JSON
aws budgets create-budget --account-id 253025918446 \
  --budget file:///tmp/solace-staging-budget.json --profile "$PROFILE"
```

## 4. Open a shell on the host (SSM, no SSH)

```bash
INSTANCE=$(aws cloudformation describe-stacks --stack-name solace-staging \
  --profile "$PROFILE" --region us-east-1 \
  --query "Stacks[0].Outputs[?OutputKey=='InstanceId'].OutputValue" --output text)
aws ssm start-session --target "$INSTANCE" --profile "$PROFILE" --region us-east-1
```
Wait for `/opt/solace-staging-ready` to exist (UserData finished installing Docker):
`sudo cloud-init status --wait` then `test -f /opt/solace-staging-ready && echo ready`. If the file is
missing, a step failed (for example the data volume did not arrive within 15 minutes, or the checksum of a tool did not
match): read `/var/log/cloud-init-output.log` and do not use the host. `/run/secrets` is a root-only tmpfs, so it is
empty after every boot.

`/var/lib/docker` (the database, the volumes and the images) is the data volume, not the root disk. `mountpoint /var/lib/docker`
must say so. Docker refuses to start without it; find out why the volume is missing, and never remove that check.

**The alarm check**, on the workstation, about 15 minutes after the ready file has appeared, and again after every stop, start or
replacement of the host:

```bash
aws cloudwatch describe-alarms --alarm-name-prefix solace-staging- --profile "$PROFILE" --region us-east-1 \
  --query "MetricAlarms[].[AlarmName,StateValue]" --output text
```
Every alarm must say `OK`. If `MemoryAlarm`, `RootDiskAlarm` or `DataDiskAlarm` still says `ALARM` after 15 minutes, its measurements do not
arrive or the limit is really passed. Nobody gets another mail about it, so a full disk would go unnoticed. On the host, read
`/opt/aws/amazon-cloudwatch-agent/logs/amazon-cloudwatch-agent.log`, and compare with `df -h / /var/lib/docker` and `free -m`. Do not go
on before all are `OK`.

## 5. Ship the code

The host gets the exact tree of a checkpoint as an archive, through the artifact bucket. It never gets a clone, a token
or git data.

On the workstation, in the repository root. `TREE` is the checkpoint's tree id. The tree must hold the encrypted file
`deploy/secrets/staging.sops.yaml` ([secrets runbook](../../docs/runbooks/secrets.md)). The check also wants it encrypted to
the deploy key of `deploy/secrets/.sops.yaml`, to every custodian of `deploy/secrets/escrow-recipients.txt` and to nobody else; **while the owner has not filled that list, it fails and nothing can be
shipped** ("Escrow" in the same runbook).

```bash
TREE=<TREE_ID>
FILE=deploy/secrets/staging.sops.yaml
BUCKET=$(aws cloudformation describe-stacks --stack-name solace-staging --profile "$PROFILE" --region us-east-1 \
  --query "Stacks[0].Outputs[?OutputKey=='ArtifactBucketName'].OutputValue" --output text)
python -m deploy.render_secrets --check --env staging --sops-file "$FILE" \
  && { [ "$(git rev-parse "$TREE:$FILE")" = "$(git hash-object "$FILE")" ] \
       || { echo "nothing was uploaded: $FILE is not the one in the tree $TREE" >&2; false; }; } \
  && git -c core.autocrlf=false -c core.eol=lf archive --format=zip -o "/tmp/$TREE.zip" "$TREE" \
  && sha256sum "/tmp/$TREE.zip" \
  && aws s3 cp "/tmp/$TREE.zip" "s3://$BUCKET/artifacts/$TREE.zip" --profile "$PROFILE" --region us-east-1
```
Note the checksum; the host compares it. When a step fails, nothing is uploaded. `nothing was uploaded: ...` means
that the encrypted file in the tree is not the one that was just checked: the checkpoint is older than the last change of a
secret. Make a new checkpoint and ship that one; the old tree would bring back values that you may have revoked. The line
ends of the workstation do not matter: git compares the content as it stores it, and the two `-c` options make
`git archive` write the files as they are in the tree, also on Windows.

On the host, in the session of section 4, as root (`sudo -i`; everything from here on needs it). The instance role may
read `artifacts/`. Whoever holds the deployer's keys can write to the bucket, so compare the checksum with the one that
you noted, before anything is unpacked.

```bash
TREE=<TREE_ID>
BUCKET=<ARTIFACT_BUCKET_NAME>
SHA256=<CHECKSUM_FROM_THE_WORKSTATION>
aws s3 cp "s3://$BUCKET/artifacts/$TREE.zip" "/tmp/$TREE.zip" --region us-east-1 \
  && echo "$SHA256  /tmp/$TREE.zip" | sha256sum -c - \
  && rm -rf /opt/solace.new && unzip -q "/tmp/$TREE.zip" -d /opt/solace.new \
  && { [ ! -e /opt/solace ] || { rm -rf /opt/solace.old && mv /opt/solace /opt/solace.old; }; } \
  && mv /opt/solace.new /opt/solace
```
Keep the directory name `/opt/solace` for every release: compose names the project and its volumes after it, so
another name would start an empty database. `/opt/solace.old` is the release before.

## 6. Bring up the stack

### 6.1 Settings

`/etc/solace/staging.env` holds the settings that are no secret (`/etc/solace/production.env` on a production host).
Write it once, from the block in `docs/STAGING-BRINGUP.md`, section 1, and check it after every change:

```bash
install -d -m 0700 /etc/solace
[ -e /etc/solace/staging.env ] || install -m 0600 /dev/null /etc/solace/staging.env
vi /etc/solace/staging.env
cd /opt/solace && docker build -f deploy/sops/Dockerfile -t solace/sops-tools .
docker run --rm --network none -v /opt/solace:/src:ro -v /etc/solace:/etc/solace:ro solace/sops-tools \
  python -m deploy.env.scan_env_file /etc/solace/staging.env
```
It must print `no secret holds a value` and exit 0. It names every secret that has a value, every line that it cannot
read and every value that you still have to choose, such as `BEDROCK_MODEL_ID` (section 0.4). Do not go on before.

**Backups to S3.** Add these three lines, with the outputs `BackupBucketName` and `BackupKmsKeyArn` of the stack. Without them the only
copy is on this host.

```
BACKUP_S3_URI=s3://<BackupBucketName>/postgres
BACKUP_KMS_KEY_ID=<BackupKmsKeyArn>
BACKUP_RETENTION_DAYS=33
```
The host has no static key for it: the agent uses the instance role, which can add and read backups but not delete one. Object
lock keeps every object for 35 days. Then it gets a delete marker, and it is gone about two days later (S3 rounds each
step up to the next midnight UTC).

**`BACKUP_RETENTION_DAYS` must stay at 33 or less**, for the local copy only. The agent uploads every local file that the bucket does not
show. If the bucket dropped a file first, the agent would upload it again, locked for another 35 days, and the data of an erased
account would stay twice as long as D-24 allows. The agent removes old files only when it makes its daily base backup, so
34 is too tight. After it was off for longer than a day it can still upload some expired files again at its first start.

### 6.2 The age key

First make sure that nothing records the session, on the workstation:

```bash
aws ssm get-document --name SSM-SessionManagerRunShell --profile "$PROFILE" --region us-east-1 \
  --query Content --output text
```
Expected: the error `InvalidDocument` (nobody has set preferences, so nothing is recorded), or a document in which
`s3BucketName` and `cloudWatchLogGroupName` are empty. **Otherwise stop**: the key would end up in that log.

Then, in the session on the host, run this block. **Paste the key only after the line `Paste the key` has appeared**: the
content of the environment's private key file, then Enter, then Ctrl-D. Nothing is shown.

```bash
unset HISTFILE     # from here on this shell saves no history
(
  umask 077
  trap 'stty echo' EXIT
  stty -echo || exit 1
  echo 'Paste the key, then press Enter and Ctrl-D:'
  key=$(cat)       # read it first: when the file cannot be written, the paste does not land at the prompt
  [ -n "$key" ] && rm -rf /run/solace-age && install -d -m 0700 /run/solace-age \
    && printf '%s\n' "$key" > /run/solace-age/key.txt && chmod 0400 /run/solace-age/key.txt \
    && echo 'The key is in place.' || echo 'The key was NOT stored. Find out why before you paste it again.'
)
```
`/run` is in memory. Never send the key through `ssm send-command`, whose parameters are kept in the command history,
through S3, or as a file on a disk.

### 6.3 Render the secrets

```bash
cd /opt/solace && mountpoint /run/secrets && docker run --rm --network none --user 0 \
  -v /opt/solace:/src:ro --mount type=bind,src=/run/secrets,dst=/run/secrets \
  --mount type=bind,src=/run/solace-age/key.txt,dst=/run/age/key.txt,readonly -e SOPS_AGE_KEY_FILE=/run/age/key.txt \
  solace/sops-tools sh -euc '
    python -m deploy.render_secrets --env staging --sops-file deploy/secrets/staging.sops.yaml --out /run/secrets/staging
    [ -e /run/secrets/staging/server.key ] || python -m scripts.db.gen_certs --out /run/secrets/staging --san postgres
    chmod 0400 /run/secrets/staging/server.key
  '
```
It prints names only. If it fails, the files of the last render are unchanged; the message names the problem. `bind source
path does not exist` for `key.txt` means that the key is not on the host: go back to 6.2. (Keep `--mount` for that file:
with `-v`, docker would create a directory in its place.) When it has worked, or when you give up, destroy the key file:

```bash
shred -u /run/solace-age/key.txt; rm -rf /run/solace-age
```

### 6.4 Before the first start

- **The backup target.** Compose never creates it, and nothing starts without it ([backup runbook](../../docs/runbooks/backup-restore.md)):

  ```bash
  install -d -m 0700 /mnt/solace-backup/postgres
  ```
  This directory is on the root disk, not on the data volume, and goes with the instance. It is only the local copy of what is in
  the bucket, and no backup by itself: set the three lines of section 6.1.
- **Old crisis events.** On a database that already holds data, look for events that wait to be sent. This version sends
  them at its first start, and they can page clinicians for crises of the past.

  ```bash
  cd /opt/solace
  export COMPOSE_ENV_FILES=/etc/solace/staging.env
  export COMPOSE_FILE=docker-compose.yml:docker-compose.prod.yml:docker-compose.observability.yml:docker-compose.backup.yml
  docker compose up -d --wait postgres
  docker compose exec -T postgres psql -U postgres -d solace -c "SELECT source_service, event_type, status, count(*), min(created_at), max(created_at) FROM event_outbox WHERE topic = 'solace.safety' AND status IN ('PENDING', 'PUBLISHING') GROUP BY 1, 2, 3"
  ```
  Every service sends its own at its first start: `orchestrator-service`, `safety-service`, `therapy-service` and
  `diagnosis-service`. When rows are listed, stop. The owner and the clinical lead decide what happens to them, and somebody
  checks whether the people behind them were helped. On an empty database there is no such table.
- **Who watches the watcher.** Nothing outside the stack notices when Prometheus, Alertmanager or the mail relay stops.
  Before real users come, the owner sets up an external check that raises an alarm when a regular signal stays away.

### 6.5 Start

```bash
cd /opt/solace
export COMPOSE_ENV_FILES=/etc/solace/staging.env
export COMPOSE_FILE=docker-compose.yml:docker-compose.prod.yml:docker-compose.observability.yml:docker-compose.backup.yml
docker compose build
```

**Does the stack run already** (a new release, a changed secret or setting)? Then first
[stop the services in order](../../docs/runbooks/deploy.md#stop-the-services-in-order), after the build: the next command stops the
database before the services, and a crisis of that moment would be lost without a trace. On the first start and after a reboot nothing
runs, so go on:

```bash
cd /opt/solace
export COMPOSE_ENV_FILES=/etc/solace/staging.env
export COMPOSE_FILE=docker-compose.yml:docker-compose.prod.yml:docker-compose.observability.yml:docker-compose.backup.yml
docker compose up -d --force-recreate
docker compose ps -a
```
Every service must become `healthy` (`pg-backup` too), and `migrate` must show `Exited (0)`: it applies the migrations on every start.
After a minute `docker compose run --rm backup status` must exit 0 and say `backup_target=s3`. The copy to a real bucket has not been
proved yet: after the first start do one restore from the bucket ([backup runbook](../../docs/runbooks/backup-restore.md), "Restore on a new host",
into a new directory and as a drill), and write the target into the drill report. Always use `--force-recreate` after a render, and stop the services in order before it. A plain `up -d` does not see that a file changed and keeps the old secrets.

**After a reboot, or when AWS recovers the instance, `/run/secrets` is empty.** The containers do not start without
their files, which is on purpose. Repeat 6.2, 6.3 and 6.5. The host alarms for a failed status check mean the same: AWS
recovers or reboots the host by itself, and the stack then waits for you.

### 6.6 The nightly check of the audit trail

A timer on the host (`solace-audit-verify.timer`, 03:20 UTC) checks the audit chain in user-service and writes the result to
`/textfile/solace_audit.prom`. While the stack is down it does nothing. The alert on the age of that file is silent until the file exists, so run the
check once after the first start and after every reboot. The backup agent must have started before, because it makes the directory writable.

```bash
systemctl list-timers solace-audit-verify.timer
systemctl start solace-audit-verify && journalctl -u solace-audit-verify -n 5 --no-pager
cd /opt/solace
export COMPOSE_ENV_FILES=/etc/solace/staging.env
export COMPOSE_FILE=docker-compose.yml:docker-compose.prod.yml:docker-compose.observability.yml:docker-compose.backup.yml
docker compose exec -T user-service ls -l /textfile/solace_audit.prom   # -rw-r--r--, and of now
```

The number and the hash of the last row of the last good night are in `/var/lib/solace-audit/tip` (root only, on the root disk, and in
the journal). The next night must find that row again, so rows that were cut off the end are noticed. `tip_regressed` or a broken chain
fails every night until somebody has looked at it ([alerting runbook](../../docs/runbooks/alerting.md)). **Never remove the file to
silence the alert.** There is one good reason: a restore to an earlier time removes rows on purpose. Then write down the old value and the
restore in the incident, remove the file and run the check again. A new host starts without the file; the old value is in the last incident or journal.

## 7. Hand back -- what Claude then drives (Stage 3)

Tell Claude the stack is green. Claude then verifies the infra-gated bucket: all 10 image
builds, crisis E2E on real Kafka, RLS + GDPR erasure on real Postgres (incl. P1-4 cross-user),
the LangGraph `AsyncPostgresSaver.setup()`, outbox two-replica double-publish, Postgres
`verify-full` + Redis TLS floors, distributed rate-limit + perf smoke, and the CI docker gates.
`scripts/seed_demo_data.py` provides the synthetic users/sessions for the E2E and RLS proofs.

## 8. Teardown (when verification is done)

First stop everything, on the host. The backup agent ships its last files, and a volume that is still mounted cannot be detached.
Without the two exports compose does not know the backup agent and leaves it running, without an error:
```bash
cd /opt/solace
export COMPOSE_ENV_FILES=/etc/solace/staging.env
export COMPOSE_FILE=docker-compose.yml:docker-compose.prod.yml:docker-compose.observability.yml:docker-compose.backup.yml
docker compose stop && docker compose ps -a
docker compose logs --tail 10 pg-backup
```
`pg-backup` must be listed as `Exited (0)`, and its last lines must end with `the spool is empty` and hold no `error:`. Otherwise the last
changes are not in the bucket: find the cause, start `postgres` and `pg-backup` again (`docker compose up -d postgres pg-backup`) and repeat the stop.

Then, on the workstation, stop the instance and note the data volume, then delete the stack. The memory and disk alarms mail once.
```bash
aws ec2 stop-instances --instance-ids "$INSTANCE" --profile "$PROFILE" --region us-east-1
aws ec2 wait instance-stopped --instance-ids "$INSTANCE" --profile "$PROFILE" --region us-east-1
aws cloudformation describe-stack-resource --stack-name solace-staging --logical-resource-id DataVolume \
  --profile "$PROFILE" --region us-east-1 --query StackResourceDetail.PhysicalResourceId --output text
aws cloudformation delete-stack --stack-name solace-staging --profile "$PROFILE" --region us-east-1
aws cloudformation wait stack-delete-complete --stack-name solace-staging --profile "$PROFILE" --region us-east-1
# optional:
aws budgets delete-budget --account-id 253025918446 --budget-name solace-staging-monthly --profile "$PROFILE"
```
Deleting the stack terminates the instance with its root disk (and the local copy of the backups on it), and removes the
`solace-staging-role` / instance profile / security group, the address, the DNS records and the alarms. These stay:

- **A snapshot of the data volume.** The volume itself goes. The snapshot holds the whole database, so it is personal data like
  the database, and D-24 gives it 35 days at most. The owner deletes it as soon as nobody needs it:

  ```bash
  VOLUME=the-volume-id-from-above
  aws ec2 describe-snapshots --owner-ids self --filters "Name=volume-id,Values=$VOLUME" --profile "$ADMIN" \
    --region us-east-1 --query "Snapshots[].[SnapshotId,StartTime]" --output text
  SNAPSHOT=the-snapshot-id
  aws ec2 delete-snapshot --snapshot-id "$SNAPSHOT" --profile "$ADMIN" --region us-east-1
  ```
- **The backup bucket and its key** (`BackupKmsKey`). The objects go by themselves about 37 days after they were written. Only the owner may
  delete the key, and only when the bucket is empty: without it no backup can be read.
- **The artifact bucket**, because a bucket that holds objects cannot be deleted. Its objects expire by themselves (14 days,
  then 14 more for old versions). When a bucket is empty: `aws s3api delete-bucket --bucket <BUCKET_NAME>`.

A new stack makes a new backup bucket and a new key, and its host cannot read the old ones. To restore from the old bucket, copy it with
the owner's credentials, `aws s3 sync s3://<OLD_BUCKET>/postgres s3://<NEW_BUCKET>/postgres --profile "$ADMIN"`, and go on with "Restore on a new host" of
the [backup runbook](../../docs/runbooks/backup-restore.md). S3 then encrypts the copies with the new key. **Every copy counts as a new
object**: it is locked and kept for another 35 days, so the data of an erased account stays longer than D-24 allows. Copy only when
you need the restore, and write the date down. The owner deletes the copies when the restored host has made its own base backup and
nobody needs an older one; that takes the right `s3:BypassGovernanceRetention`.

To revoke the deployer grant, with admin credentials. If the user's access keys may have leaked, switch them off
first. That stops everything else that uses these keys, so the owner makes a new key for that work afterwards. Do
not attach the policies again before this is done:
```bash
aws iam list-access-keys --user-name MedCodex-Local --profile "$ADMIN"
KEY_ID=the-AccessKeyId-that-leaked   # repeat the next command for each leaked key
aws iam update-access-key --user-name MedCodex-Local --access-key-id "$KEY_ID" --status Inactive --profile "$ADMIN"
```
Then detach the policies, before the checks below, so that no new role can appear:
```bash
for policy in SolaceStagingDeployerForMedCodexLocal SolaceStagingHostForMedCodexLocal SolaceStagingRolesForMedCodexLocal; do
  aws iam detach-user-policy --user-name MedCodex-Local \
    --policy-arn "arn:aws:iam::253025918446:policy/$policy" --profile "$ADMIN"
done
# roles outlive the grant, and whoever they trust can still assume them; after the teardown none may be left
# (by ARN, not by name: a role with a solace-staging-* path can have any name)
aws iam list-roles --profile "$ADMIN" --output text \
  --query "Roles[?contains(Arn, ':role/solace-staging-')].RoleName"
```
If a role is still listed, delete each one:
```bash
ROLE=solace-staging-leftover
for arn in $(aws iam list-attached-role-policies --role-name "$ROLE" --profile "$ADMIN" \
    --query "AttachedPolicies[].PolicyArn" --output text); do
  aws iam detach-role-policy --role-name "$ROLE" --policy-arn "$arn" --profile "$ADMIN"
done
for name in $(aws iam list-role-policies --role-name "$ROLE" --profile "$ADMIN" \
    --query "PolicyNames[]" --output text); do
  aws iam delete-role-policy --role-name "$ROLE" --policy-name "$name" --profile "$ADMIN"
done
for profile in $(aws iam list-instance-profiles-for-role --role-name "$ROLE" --profile "$ADMIN" \
    --query "InstanceProfiles[].InstanceProfileName" --output text); do
  aws iam remove-role-from-instance-profile --instance-profile-name "$profile" --role-name "$ROLE" --profile "$ADMIN"
  aws iam delete-instance-profile --instance-profile-name "$profile" --profile "$ADMIN"
done
aws iam delete-role --role-name "$ROLE" --profile "$ADMIN"
```

Then look for instances. The deployer can start one outside the stack and remove its tag, so this shows every
instance of the region. After the teardown, only instances that you know from other work may be listed; terminate
any other one.
```bash
aws ec2 describe-instances --profile "$ADMIN" --region us-east-1 --output table \
  --filters "Name=instance-state-name,Values=pending,running,stopping,stopped" \
  --query "Reservations[].Instances[].[InstanceId,LaunchTime,IamInstanceProfile.Arn]"
```

Then check the buckets. The teardown keeps both buckets and their policies, and the deployer could change the
policy, the default encryption, the expiry and the default lock of every `solace-staging-*` bucket:
```bash
for bucket in $(aws s3api list-buckets --profile "$ADMIN" --output text \
    --query "Buckets[?starts_with(Name, 'solace-staging-')].Name"); do
  echo "== $bucket"
  aws s3api get-bucket-policy --bucket "$bucket" --profile "$ADMIN" --query Policy --output text
  aws s3api get-bucket-encryption --bucket "$bucket" --profile "$ADMIN"
  aws s3api get-bucket-lifecycle-configuration --bucket "$bucket" --profile "$ADMIN"
  aws s3api get-object-lock-configuration --bucket "$bucket" --profile "$ADMIN"
done
```
Expected for each bucket: a policy with one statement, `DenyPlainHttp`, whose `Effect` is `Deny`; and the
encryption `aws:kms`, without a `KMSMasterKeyID` for the artifact bucket and with the `BackupKmsKeyArn` of the stack for the
backup bucket. Then one lifecycle rule, enabled and without a prefix, and the default lock:

| Bucket | `Expiration` and `NoncurrentVersionExpiration`, days | Default lock |
|---|---|---|
| Artifact bucket | 14 and 14 | none, the command says `ObjectLockConfigurationNotFoundError` |
| Backup bucket | 35 and 1 | `GOVERNANCE`, 35 days |

If the expiry or the lock of the backup bucket differs, newer backups may be gone already or go tonight. Stop that first with
`aws s3api delete-bucket-lifecycle --bucket <BACKUP_BUCKET> --profile "$ADMIN"`, then set both to the values of the table again.

A `NoSuchBucketPolicy` error lets no outsider in, but the
template's buckets always have a policy, so it means that someone removed it. If anything differs, or if the user's
access keys leaked, do not use the artifact bucket again: its archives may have been replaced, and the host runs them.
Keep the backup bucket, whose locked objects may be the only backup, but trust its files only after a restore drill.
Delete the stack if it still exists; a new stack gets a new bucket. A policy that differs must go at once,
because it may let another account in:
```bash
BUCKET=solace-staging-unexpected
aws s3api delete-bucket-policy --bucket "$BUCKET" --profile "$ADMIN"
```

Then look at the snapshots, the keys, the alarms, the mail addresses of the alarms and the DNS records:
```bash
aws ec2 describe-snapshots --owner-ids self --profile "$ADMIN" --region us-east-1 --output table \
  --query "Snapshots[].[SnapshotId,VolumeId,StartTime]"
for key in $(aws kms list-keys --profile "$ADMIN" --region us-east-1 --query "Keys[].KeyId" --output text); do
  aws kms describe-key --key-id "$key" --profile "$ADMIN" --region us-east-1 \
    --query "KeyMetadata.[KeyId,KeyManager,KeyState,Description]" --output text
  aws kms get-key-policy --key-id "$key" --policy-name default --profile "$ADMIN" --region us-east-1 --output text
done
aws cloudwatch describe-alarms --profile "$ADMIN" --region us-east-1 --output table \
  --query "MetricAlarms[].[AlarmName,join(' ',AlarmActions)]"
aws sns list-subscriptions --profile "$ADMIN" --region us-east-1 --output table \
  --query "Subscriptions[].[TopicArn,Protocol,Endpoint]"
ZONE_ID=the-zone-of-the-domain
aws route53 list-resource-record-sets --hosted-zone-id "$ZONE_ID" --profile "$ADMIN" --output table \
  --query "ResourceRecordSets[?Type=='A'].[Name,ResourceRecords[0].Value]"
```
Expected: only snapshots that you know (each holds a database; delete it as above); for each key with the manager `CUSTOMER`, a policy
that names only this account's `root`; no alarm that reboots an instance of other work; no mail address that you do not know; and A records
that point only at your hosts. A record that points elsewhere sends the users to somebody else, so correct it first.

Also left can be stacks, security groups, instance profiles, budgets, SES identities, empty volumes, Elastic IP addresses (each
costs money until it is released), alarm topics and the service-linked role of the alarms. They give nobody
access.
