# Solace-AI AWS Staging Deploy Runbook

The AWS-specific wrapper around `docs/STAGING-BRINGUP.md`. It creates the staging host
with CloudFormation, then runs the documented bring-up on it over SSM. Ephemeral and
cost-capped; **synthetic data only** until the go-live gate (D-31) is recorded as passed.

Artifacts in this folder:
- `solace-staging.yaml` -- the CloudFormation template (cfn-lint clean).
- `solace-staging-deployer-policy.json` -- the deployer IAM policy (section 0 attaches it, with the
  role policy and the permissions boundary that section 0.1 creates).
- `AWS-STAGING-IAM-SETUP.pdf` -- the older grant guide. Section 0 replaces it: do not attach the
  AWS-managed policies it lists.

Account `253025918446`, region `us-east-1`. All resources are named/tagged `solace-staging`.

---

## 0. Prerequisite: AWS access

Nothing below has been run yet: these are owner steps. Until the policies are attached and the check in
0.2 passes, every real-infra test runs on local Docker.

### 0.1 The deployer grant (owner, admin credentials)

The deployer is the existing IAM user `MedCodex-Local` (CLI profiles `default` and `medcodex-local`).
It needs two customer managed policies: `solace-staging-deployer-policy.json`, and the role policy below
(together they exceed the 6,144 characters one policy may hold). They are managed policies because inline
user policies are capped at 2,048 characters. No AWS-managed policy is needed beside them.

A third policy, `solace-staging-boundary`, is a permissions boundary. It is never attached to a user and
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
parameters (D-07), Bedrock invoke, and the objects of this account's `solace-staging-*` buckets with their key.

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
After a change to any of the three documents, publish it with
`aws iam create-policy-version --set-as-default`.

What the grant still means: whoever holds the user's access keys controls the staging host and its bucket,
and can create `solace-staging-*` roles, up to the boundary, that anyone they choose may assume. They can also
let another account into a `solace-staging-*` bucket through its bucket policy. Such a role or bucket policy
keeps working after the policies are detached, so revoke with every step of section 8.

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
# expected: implicitDeny
check "iam:CreateRole iam:PutRolePolicy iam:AttachRolePolicy" "arn:aws:iam::$ACCT:role/solace-staging-role"
check "iam:PutRolePermissionsBoundary iam:DeleteRolePermissionsBoundary iam:UpdateAssumeRolePolicy" \
  "arn:aws:iam::$ACCT:role/solace-staging-role"
check iam:CreatePolicyVersion "arn:aws:iam::$ACCT:policy/solace-staging-boundary"
check ec2:RunInstances "arn:aws:ec2:us-east-1::image/ami-check" ec2:Owner "$ACCT"
check ec2:RunInstances "arn:aws:ec2:us-east-1:$ACCT:security-group/sg-other"
check ec2:TerminateInstances "arn:aws:ec2:us-east-1:$ACCT:instance/i-other"
check ssm:GetParameters "arn:aws:ssm:us-east-1:$ACCT:parameter/check"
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
- The checkpoint tree's archive goes to `artifacts/<tree>.zip` in the bucket of the `ArtifactBucketName`
  output. The host may read `artifacts/` but never write to it.
- The gate runs through `aws ssm send-command` with the `AWS-RunShellScript` document. Results come
  back from `gate/<tree>/`: the host writes `gate/<tree>/results/` and `gate/<tree>/ssm-output/`.
  Everything in the bucket expires after 14 days, so copy what must be kept.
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

```bash
aws cloudformation create-stack \
  --stack-name solace-staging \
  --template-body file://solace-staging.yaml \
  --capabilities CAPABILITY_NAMED_IAM \
  --parameters \
      ParameterKey=SubnetId,ParameterValue=<SUBNET_ID> \
      ParameterKey=InstanceType,ParameterValue=m5.xlarge \
      ParameterKey=EnvironmentName,ParameterValue=staging \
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
missing, a step failed (for example a tool whose checksum did not match): read
`/var/log/cloud-init-output.log` and do not use the host. `/run/secrets` is a root-only tmpfs, so it is
empty after every boot.

## 5. Ship the code

The host gets the exact tree of a checkpoint as an archive, through the artifact bucket. It never gets a clone, a token
or git data.

On the workstation, in the repository root. `TREE` is the checkpoint's tree id. The tree must hold the encrypted file
`deploy/secrets/staging.sops.yaml` ([secrets runbook](../../docs/runbooks/secrets.md)).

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

- **Old crisis events.** On a database that already holds data, look for events that wait to be sent. This version sends
  them at its first start, and they can page clinicians for crises of the past.

  ```bash
  cd /opt/solace
  export COMPOSE_ENV_FILES=/etc/solace/staging.env
  export COMPOSE_FILE=docker-compose.yml:docker-compose.prod.yml:docker-compose.observability.yml
  docker compose up -d --wait postgres
  docker compose exec -T postgres psql -U postgres -d solace -c "SELECT status, topic, count(*), min(created_at), max(created_at) FROM event_outbox WHERE source_service = 'orchestrator-service' AND status IN ('PENDING', 'PUBLISHING') GROUP BY 1, 2"
  ```
  When rows are listed, stop. The owner and the clinical lead decide what happens to them, and somebody checks whether
  the people behind them were helped. On an empty database there is no such table.
- **Who watches the watcher.** Nothing outside the stack notices when Prometheus, Alertmanager or the mail relay stops.
  Before real users come, the owner sets up an external check that raises an alarm when a regular signal stays away.

### 6.5 Start

```bash
cd /opt/solace
export COMPOSE_ENV_FILES=/etc/solace/staging.env
export COMPOSE_FILE=docker-compose.yml:docker-compose.prod.yml:docker-compose.observability.yml
docker compose build
docker compose up -d --force-recreate
docker compose ps -a
```
Every service must become `healthy`, and `migrate` must show `Exited (0)`: it applies the migrations on every start.
Always use `--force-recreate` after a render. A plain `up -d` does not see that a file changed and keeps the old secrets.

**After a reboot, or when AWS recovers the instance, `/run/secrets` is empty.** The containers do not start without
their files, which is on purpose. Repeat 6.2, 6.3 and 6.5.

## 7. Hand back -- what Claude then drives (Stage 3)

Tell Claude the stack is green. Claude then verifies the infra-gated bucket: all 10 image
builds, crisis E2E on real Kafka, RLS + GDPR erasure on real Postgres (incl. P1-4 cross-user),
the LangGraph `AsyncPostgresSaver.setup()`, outbox two-replica double-publish, Postgres
`verify-full` + Redis TLS floors, distributed rate-limit + perf smoke, and the CI docker gates.
`scripts/seed_demo_data.py` provides the synthetic users/sessions for the E2E and RLS proofs.

## 8. Teardown (when verification is done)

```bash
aws cloudformation delete-stack --stack-name solace-staging --profile "$PROFILE" --region us-east-1
aws cloudformation wait stack-delete-complete --stack-name solace-staging --profile "$PROFILE" --region us-east-1
# optional:
aws budgets delete-budget --account-id 253025918446 --budget-name solace-staging-monthly --profile "$PROFILE"
```
Deleting the stack terminates the instance and its EBS volume (DeleteOnTermination=true) and
removes the `solace-staging-role` / instance profile / security group. The artifact bucket is kept,
because a bucket that holds objects cannot be deleted. Its objects expire by themselves (14 days, then 14
more for old versions); when it is empty: `aws s3api delete-bucket --bucket <ArtifactBucketName>`.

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
for policy in SolaceStagingDeployerForMedCodexLocal SolaceStagingRolesForMedCodexLocal; do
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

Then check the buckets. The teardown keeps the artifact bucket and its policy, and the deployer could change the
policy and the default encryption of every `solace-staging-*` bucket:
```bash
for bucket in $(aws s3api list-buckets --profile "$ADMIN" --output text \
    --query "Buckets[?starts_with(Name, 'solace-staging-')].Name"); do
  echo "== $bucket"
  aws s3api get-bucket-policy --bucket "$bucket" --profile "$ADMIN" --query Policy --output text
  aws s3api get-bucket-encryption --bucket "$bucket" --profile "$ADMIN"
done
```
Expected for each bucket: a policy with one statement, `DenyPlainHttp`, whose `Effect` is `Deny`; and the
encryption `aws:kms` without a `KMSMasterKeyID`. A `NoSuchBucketPolicy` error lets no outsider in, but the
template's bucket always has a policy, so it means that someone removed it. If anything differs, or if the user's
access keys leaked, do not use the bucket again: its archives may have been replaced, and the host runs them.
Delete the stack if it still exists; a new stack gets a new bucket. A policy that differs must go at once,
because it may let another account in:
```bash
BUCKET=solace-staging-unexpected
aws s3api delete-bucket-policy --bucket "$BUCKET" --profile "$ADMIN"
```

Also left can be stacks, security groups, instance profiles, budgets and SES identities. They give nobody
access.
