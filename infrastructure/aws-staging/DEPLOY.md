# Solace-AI AWS Staging Deploy Runbook

The AWS-specific wrapper around `docs/STAGING-BRINGUP.md`. It creates the staging host
with CloudFormation, then runs the documented bring-up on it over SSM. Ephemeral and
cost-capped; **synthetic data only** until the go-live gate (D-31) is recorded as passed.

Artifacts in this folder:
- `solace-staging.yaml` -- the host. `solace-mail.yaml` -- the crisis mail (SES and its user). `solace-staging-watch.yaml` -- the
  watcher outside the host and the budget.
- `solace-staging-deployer-policy.json`, `solace-staging-deployer-host-policy.json`, `solace-staging-roles-policy.json` and
  `solace-staging-boundary.json` -- the four IAM policies of the grant (section 0.1).
- `guard/solace-staging.guard` -- the cfn-guard rules for the host template (encrypted disks, only ports 80 and 443,
  private and versioned buckets, rotating keys).
- `AWS-STAGING-IAM-SETUP.pdf` -- the older grant guide, replaced by this guide: do not follow it, and do not attach the
  AWS-managed policies it lists.

Account `253025918446`, region `us-east-1`. All resources are named/tagged `solace-staging`.

---

## The order for the owner

Step 1 ends with the Python of the tool. On Windows, open PowerShell in the repository root, the folder in which this repository lies on your computer, and
type these lines once. `py` comes with Python; when `py -3.12 --version` does not answer `Python 3.12`, install that version first.

```powershell
py -3.12 -m venv .venv
py -3.12 -m pip install "uv==0.8.2"
py -3.12 -m uv pip sync --python .venv\Scripts\python.exe --require-hashes requirements-dev.lock
```

When requirements-dev.lock has changed since, type the last line again. The folder `.venv` needs no "activation".

`init`, `stack` and the other commands in this table are those of the tool. Type them in PowerShell, in the repository root too, like this:

```powershell
.venv\Scripts\python.exe -m deploy.aws init
.venv\Scripts\python.exe -m deploy.aws preflight
```

Without `--execute` or `--apply` the tool changes nothing and only shows what it would do. `stack <name> --plan` shows a change set, and
`stack <name> --execute <change set>` runs exactly that one. Most commands end with what comes next. Nothing here has run on AWS yet.

When PowerShell answers that running scripts is disabled (step 8), type `Set-ExecutionPolicy -Scope Process Bypass` first. It counts for that
window only.

| # | Step | Needs |
|---|---|---|
| 1 | Install Git, [Python 3.12](https://www.python.org/downloads/release/python-31210/) ("Windows installer (64-bit)"), the AWS CLI v2, the [Session Manager plugin](https://docs.aws.amazon.com/systems-manager/latest/userguide/install-plugin-windows.html) and Docker Desktop; make the `.venv` with the first block above | the Windows machine, with administrator rights for the plugin |
| 2 | `init`, fill in the settings file that it names, then `preflight` | two AWS CLI profiles (admin and deployer), the domain and its DNS, a public subnet (section 1, with the admin profile), the mailboxes, a second mail provider for the alerts (D-12) |
| 3 | `stack grant`, then `check-grant` (sections 0.1, 0.2) | the admin profile (X-01) |
| 4 | `stack mail`; ask for SES production access in the AWS console, early, because AWS decides on it (section 0.3) | the admin profile; the DNS of the domain (X-03) |
| 5 | `models`, choose one, put its two lines into the settings file (`models --profile-id <id>`), then `models --try <id> --apply` (section 0.4) | the admin profile with the right to subscribe to a model (X-08) |
| 6 | `stack host`; confirm the mail of SNS; `status` until every alarm of the host says `OK` (sections 2 and 4) | steps 3 and 5 |
| 7 | `stack watch`; confirm its mail too (section 3). Its three alarms may mail once now and say `ALARM` until step 11, because no heartbeat comes yet: do not wait for them | the admin profile, step 6: the budget has to count from the first day of the host |
| 8 | `preflight --for gate`, then `.\scripts\test\release_gate.ps1 -Rev <commit> -Environment production` (section 0.5) | step 6 and no secret; the stack does not run on the host; the workstation stays awake (up to 24 hours; -TimeoutHours allows up to 48; the rehearsal took 13) |
| 9 | Two custodians make their keys; then the environment's key and the SOPS file in `secrets-shell` ([secrets runbook](../../docs/runbooks/secrets.md)); then `smtp-credentials` | the custodians (X-07), step 4, the login of the alert relay |
| 10 | Commit the encrypted file, `preflight --for ship`, then `ship --rev <commit>` (section 5) | steps 6 and 9 |
| 11 | `preflight --for start`, then `session`; on the host `sudo -i`, then `unlock` and `first-start` (section 6) | step 10, the age key of the environment, DNS records that work |
| 12 | Wait until the three alarms of `watch` say `OK`. Stop Alertmanager once, wait for the mail, and start it again ([the proof of the watcher](../../docs/runbooks/deploy.md#prove-that-the-watcher-works)). Then the test alert, the test clinicians and a test page ([alerting](../../docs/runbooks/alerting.md), [clinicians](../../docs/runbooks/clinician-onboarding.md)) | steps 7 and 11; while SES is in its sandbox, only verified mailboxes get mail |
| 13 | `drill` on the host; then practise `replace-host`. The new host has no code, settings or secrets, so repeat steps 10 and 11 and switch the watcher on again (section 3.1). Then one rotation of a secret and one [rollback](../../docs/runbooks/deploy.md#rollback) | step 12, synthetic data only |
| 14 | Tear the staging host down (section 8). Write `environment: production` into the settings file and repeat step 6. Repeat step 9 for production ([the same blocks](../../docs/runbooks/secrets.md#create-the-file-of-an-environment) with `production` in place of `staging`; they add the second rule and keep the files of staging) and commit the encrypted file. Repeat step 8 for that commit, before anything is started: it is the one that goes live. Then repeat steps 10 to 12, and switch the mails of the watcher on again (section 3.1) | an age key and secrets of their own for production; a day for the gate |
| 15 | `preflight --for pilot`, tick the [readiness review](../../docs/release/PRR.md) with the evidence, admit the named users | on-call clinicians (X-05), the legal review (X-06), the list of users, SES production access |

When a repair in steps 9 to 13 changes the commit, repeat step 8 for the new one, with the staging stack
[stopped in order](../../docs/runbooks/deploy.md#stop-the-services-in-order). Then bring the new commit to the host with steps 10 and 11, and switch the
watcher on again (section 3.1).

Three choices are yours: who the two custodians are, which second mail provider carries the alerts, and whether the pilot gets a new
host (step 14). A new host is recommended: an existing one keeps parts of its staging setup (section 2.1), and no synthetic data
then stays in the pilot's database.

**The shells.** Each section below shows the tool first, then the way by hand. Blocks marked `powershell` are for PowerShell. The blocks marked `bash`
that use a `--profile` are for Git Bash, which comes with Git for Windows, in this folder unless the text says otherwise; nobody has tried them on
Windows yet. The other `bash` blocks run on the host. `$PROFILE` is the deployer's profile, and `$ADMIN` is yours with admin
rights. Set both first in every new Git Bash window:

```bash
PROFILE=medcodex-local
ADMIN=your-admin-profile
```

PowerShell has a `$PROFILE` of its own, so put the names in by hand there.

---

## 0. Prerequisite: AWS access

Nothing below has been run yet: these are owner steps. Until the policies are attached and the check in
0.2 passes, every real-infra test runs on local Docker. Until the stack exists too, the backups and the restore drill use
the local encrypted-volume target, and the drill report says so.

### 0.1 The deployer grant (owner, admin credentials)

The deployer is the existing IAM user `MedCodex-Local` (CLI profiles `default` and `medcodex-local`).
It needs three customer managed policies: `solace-staging-deployer-policy.json`,
`solace-staging-deployer-host-policy.json` (address, DNS, data volume, backup bucket and key, alarms, the check of 0.2), and
`solace-staging-roles-policy.json` (together they exceed the 6,144 characters one policy may hold). They are managed policies because inline
user policies are capped at 2,048 characters. No AWS-managed policy is needed beside them.

A fourth policy, `solace-staging-boundary` (`solace-staging-boundary.json`), is a permissions boundary. It is never attached to a user and
grants nothing: it is the most that a `solace-staging-*` role may ever hold. Without it the user could
create a role that trusts the user itself, give it every permission and assume it directly, with no
instance involved. The user cannot change or remove the boundary, so create and edit it only with admin
credentials.

**With the tool.** It looks for older roles, puts the zone into the host policy and makes all four policies as one stack, `solace-grant`,
from the files of this folder:

```powershell
.venv\Scripts\python.exe -m deploy.aws stack grant --plan
.venv\Scripts\python.exe -m deploy.aws stack grant --execute <change set>
```

**What your admin profile does.** The deployer may do none of the changes below, and everything else runs with its profile. The tool says so each
time before it uses yours:

| Command | What it asks AWS |
|---|---|
| `stack grant`, `stack mail` and `stack watch` | `cloudformation:DescribeStacks`, `cloudformation:DescribeStackEvents`, `cloudformation:CreateChangeSet`, `cloudformation:DescribeChangeSet`, `cloudformation:ExecuteChangeSet` and `cloudformation:TagResource`, for these three stacks; CloudFormation then makes their parts with your rights |
| `stack grant` | first `iam:ListRoles`, `iam:GetRole`, `iam:GetPolicy`, `route53:GetHostedZone` and `servicequotas:GetServiceQuota`, only to look |
| `models --try <id>` | `bedrock:InvokeModel`, four times with a made-up sentence |
| `smtp-credentials` | `iam:ListAccessKeys`, `iam:CreateAccessKey` and `iam:UpdateAccessKey`, for the user `solace-staging-mail-sender` only |

You also type a few commands of the AWS CLI with it: the subnet (section 1), the mails of the watcher (section 3.1) and the teardown (section 8).

**By hand,** in this order, from this folder. Use one way or the other: a policy that exists already stops the second one.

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
aws iam create-policy --policy-name solace-staging-boundary \
  --policy-document file://solace-staging-boundary.json --profile "$ADMIN"
```

**Step 3: create and attach the role policy.** Every action that can give a role permissions requires the
boundary.

```bash
aws iam create-policy \
  --policy-name SolaceStagingRolesForMedCodexLocal \
  --policy-document file://solace-staging-roles-policy.json --profile "$ADMIN"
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
sed "s/HOSTEDZONEIDNOTSET/$ZONE_ID/" solace-staging-deployer-host-policy.json >host-policy-with-zone.json
aws iam create-policy \
  --policy-name SolaceStagingHostForMedCodexLocal \
  --policy-document file://host-policy-with-zone.json --profile "$ADMIN"
aws iam attach-user-policy --user-name MedCodex-Local \
  --policy-arn arn:aws:iam::253025918446:policy/SolaceStagingHostForMedCodexLocal \
  --profile "$ADMIN"
rm host-policy-with-zone.json
```
After a change to any of the four files, publish it with
`aws iam create-policy-version --set-as-default` (the host policy after the same `sed`), or make a new plan with the tool.

What the grant still means: whoever holds the user's access keys controls the staging host and its bucket,
and can create `solace-staging-*` roles, up to the boundary, that anyone they choose may assume. They can also
let another account into a `solace-staging-*` bucket through its bucket policy, and change, silence or delete every
`solace-staging-*` alarm, those of the watcher included.

They can also delete the SES identity of the domain and change or delete the budget `solace-staging-watch-monthly`, although no step of this guide uses
these rights any more. Without the identity SES refuses every crisis mail, and the watcher does not notice, because the relay still accepts the login.

A role or bucket policy that they made keeps working after the policies are detached, so revoke with every step of section 8.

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

After attaching, repeat it. The tool asks everything in the table below and names each answer that is not the expected one:

```powershell
.venv\Scripts\python.exe -m deploy.aws check-grant
```

By hand: the statements are scoped by resource and tag, so a simulation without them reports a denial that is not real.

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
check cloudformation:DescribeStacks "arn:aws:cloudformation:us-east-1:$ACCT:stack/solace-staging-watch/check"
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
check iam:SimulatePrincipalPolicy "arn:aws:iam::$ACCT:user/MedCodex-Local"
# expected: implicitDeny
check "cloudformation:CreateChangeSet cloudformation:DeleteStack" \
  "arn:aws:cloudformation:us-east-1:$ACCT:stack/solace-staging-watch/check"
check "iam:CreateRole iam:PutRolePolicy iam:AttachRolePolicy" "arn:aws:iam::$ACCT:role/solace-staging-role"
check "iam:PutRolePermissionsBoundary iam:DeleteRolePermissionsBoundary iam:UpdateAssumeRolePolicy" \
  "arn:aws:iam::$ACCT:role/solace-staging-role"
check iam:CreatePolicyVersion "arn:aws:iam::$ACCT:policy/solace-staging-boundary"
check ec2:RunInstances "arn:aws:ec2:us-east-1::image/ami-check" ec2:Owner "$ACCT"
check ec2:RunInstances "arn:aws:ec2:us-east-1:$ACCT:security-group/sg-other"
check ec2:TerminateInstances "arn:aws:ec2:us-east-1:$ACCT:instance/i-other"
check ssm:GetParameters "arn:aws:ssm:us-east-1:$ACCT:parameter/check"
check ec2:DeleteVolume "arn:aws:ec2:us-east-1:$ACCT:volume/vol-other"
check iam:SimulatePrincipalPolicy "arn:aws:iam::$ACCT:user/another"
check "kms:ScheduleKeyDeletion kms:DisableKey kms:PutKeyPolicy" "arn:aws:kms:us-east-1:$ACCT:key/check"
# expected: explicitDeny
check "s3:DeleteObjectVersion s3:BypassGovernanceRetention" "arn:aws:s3:::solace-staging-backupbucket-check/wal/check"
```

### 0.3 Owner actions before real-user traffic

- [x] The AWS BAA in AWS Artifact: the owner confirmed on 2026-11-02 that it is in place (X-02).
- [ ] Get access to the Anthropic model in Amazon Bedrock, us-east-1. AWS opens a model by itself at the first call, when that call comes
      from somebody with the rights `aws-marketplace:Subscribe`, `aws-marketplace:Unsubscribe` and `aws-marketplace:ViewSubscriptions` and
      the account has a valid way to pay. The host has none of these rights, so **make the first call with the admin profile** (0.4). For Anthropic models
      older than Claude Opus 4.7 the account must first send the use-case form, once: Bedrock console, "Model catalog", the
      model ([AWS: model access](https://docs.aws.amazon.com/bedrock/latest/userguide/model-access.html)).
- [ ] Choose the model with the check in 0.4 (X-08). While `BedrockInvokeResourceArns` is empty the host
      may invoke no model.
- [ ] Set up the crisis mail (X-03) with the stack `solace-mail`: the SES domain identity with its three DKIM records, and the IAM user
      `solace-staging-mail-sender`, which may only send, and only from one address. The grant of 0.1 allows neither the
      user nor CNAME records, so it runs with the admin profile:

      ```powershell
      .venv\Scripts\python.exe -m deploy.aws stack mail --plan
      ```

      By hand, with an empty `HostedZoneId` when the DNS is not in Route 53. Then make the three CNAME records of its outputs yourself:

      ```bash
      aws cloudformation create-stack --stack-name solace-mail --template-body file://solace-mail.yaml \
        --capabilities CAPABILITY_NAMED_IAM --tags Key=Project,Value=solace-staging \
        --parameters ParameterKey=DomainName,ParameterValue=<DOMAIN> \
            ParameterKey=HostedZoneId,ParameterValue=<HOSTED_ZONE_ID> \
            ParameterKey=SenderAddress,ParameterValue=<EMAIL_FROM_EMAIL> \
        --profile "$ADMIN" --region us-east-1
      ```
- [ ] Request SES production access (SES console, "Account dashboard"). Until AWS grants it, mail goes only to mailboxes that you
      verified in SES, so a crisis page to anybody else is lost.
- [ ] Make the SMTP login of that user, after the SOPS file exists. The tool keeps the access key in memory and puts only the SMTP user name and
      password into the encrypted file:

      ```powershell
      .venv\Scripts\python.exe -m deploy.aws smtp-credentials --apply
      ```

      Never store the secret access key itself. The instance role has no SES permission.

### 0.4 The model check

`models` lists what the account offers, with `--profile-id <id>` also the ARNs of an inference profile. `models --try <id> --apply` makes the four synthetic
calls below with the admin profile, with the `bedrock_effort` of the settings file, and the first one also opens the model for the account. It says
`FAILED` when an answer does not end with `end_turn` or comes too late:

```powershell
.venv\Scripts\python.exe -m deploy.aws models
```

By hand:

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

**The model must take the requests of the product.** A model that is in the list can still refuse every request: the services
would start, `/ready` would be green, and no user would ever get an answer of the model. So before the id goes into the
settings, make the four calls below with it, in the shape of our client. The texts are synthetic; never use the words of a person.

```bash
MODEL=<BEDROCK_MODEL_ID>
ask() {  # the room for the answer, then more arguments
  local room=$1; shift
  aws bedrock-runtime converse --region us-east-1 --profile "$ADMIN" --model-id "$MODEL" \
    --system '[{"text":"You are a test. Answer with one short JSON object."}]' \
    --messages '[{"role":"user","content":[{"text":"Synthetic test: say that it works."}]}]' \
    --inference-config "{\"maxTokens\":$room}" "$@" --query "[stopReason,output.message.content[].text]" --output json
}
ask 2100     # the intent classifier
ask 2300     # the safety assessor
ask 2500     # the chat
ask 3024     # therapy
```

- [ ] Every call answers with `end_turn` and a text. `BEDROCK_REASONING_TOKENS` (2000) is in these numbers: a model that
      thinks spends `maxTokens` on its reasoning too. `max_tokens` means that it needs more room, or less effort.
- [ ] Each call is well inside the time limits of the product: 1.5 s for the safety assessor, 4 s for the intent classifier,
      10 s for the chat. A model that thinks is often slower. Then try `BEDROCK_EFFORT=low`, by adding
      `--additional-model-request-fields '{"output_config":{"effort":"low"}}'` to the calls. A model without effort levels
      refuses it; leave the variable empty for that one. With the tool it is `bedrock_effort` in the settings file.
- [ ] No sampling setting is sent. Set `BEDROCK_SEND_TEMPERATURE=true` only for a model that takes a temperature: the
      Anthropic models from Claude Opus 4.7 on refuse one that is not the default. The proof is one call with
      `--inference-config '{"maxTokens":2100,"temperature":0.2}'`: a `ValidationException` means that it must stay `false`.

### 0.5 The release-gate path (WS-05.19, D-25)

- The preflight only reads: `DescribeStacks`, `DescribeInstanceInformation`, and the
  `iam:SimulatePrincipalPolicy` call that the host policy allows for this user's own ARN only.
- It needs the host of section 2 and no secret: no SOPS file and no age key. The stack itself must not run on the host at that time, because the gate
  starts a whole strict stack of its own: it stops when the stack runs, when less than 12 GB of memory is free, or when another gate runs. **Never
  start it beside a stack with users.** On a host that has run the stack, first silence the watcher (section 3.1),
  [stop the services in order](../../docs/runbooks/deploy.md#stop-the-services-in-order) and then `docker compose stop`.
- It removes its stack, its images and its files at the end. When it was cut off (this computer slept, the host started again, somebody cancelled the command):
  [When a gate was cut off](../../docs/runbooks/deploy.md#when-a-gate-was-cut-off).
- With another name than `medcodex-local` for the deployer's profile, add `-AwsProfile <name>`; `preflight --for gate` shows the whole command.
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

Use your admin profile: the settings file needs the subnet in step 2, and the deployer may read nothing here before the grant of step 3. In PowerShell, as one line:

```powershell
aws ec2 describe-subnets --profile <ADMIN_PROFILE> --region us-east-1 --filters "Name=vpc-id,Values=vpc-07664ce966d106387" "Name=map-public-ip-on-launch,Values=true" --query "Subnets[].{Subnet:SubnetId,AZ:AvailabilityZone}" --output table
```

Or in Git Bash:

```bash
VPC=vpc-07664ce966d106387
aws ec2 describe-subnets --profile "$ADMIN" --region us-east-1 \
  --filters "Name=vpc-id,Values=$VPC" "Name=map-public-ip-on-launch,Values=true" \
  --query "Subnets[].{Subnet:SubnetId,AZ:AvailabilityZone}" --output table
```
Pick any `SubnetId` from the list.

## 2. Create the stack

The `solace-staging-boundary` policy of section 0.1 must exist first: the template's role names it. With the tool:

```powershell
.venv\Scripts\python.exe -m deploy.aws stack host --plan
.venv\Scripts\python.exe -m deploy.aws stack host --execute <change set>
.venv\Scripts\python.exe -m deploy.aws status
```

By hand, with these parameters:

| Parameter | What to give |
|---|---|
| `OnCallEmail` | The mailbox that gets the host alarms. It has no default. |
| `DomainName` | The `DOMAIN` of the settings file (section 6.1). Leave it out when the DNS is not in Route 53. |
| `HostedZoneId` | The Route 53 public zone of that domain, the one of step 5 in section 0.1. Both or neither: with one of them alone no record is made. |
| `EnvironmentName` | `staging`, or `production` for the pilot. It is final for this host (section 2.1). |
| `InstanceType` | `m5.xlarge` or larger. `m5.large` is too small for the strict stack. |
| `AllowedHttpCidr` | Leave it out. The default is everyone, because the certificate check comes from anywhere on port 80. |
| `DataVolumeSizeGb` | The size of the data volume, 100 by default, and no less: the caps of all stores and the room of Postgres need it. It can grow later, never shrink. |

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
- **DNS.** Without `HostedZoneId`, create five A records yourself, for the domain and for its names `api`, `auth`, `grafana` and `jaeger`,
  to the address of the output `PublicIp`. It stays the same when the host stops, starts or is replaced. Caddy gets its
  certificates only after the records work.
- **When the stack fails** at `ElasticIpAssociation` and the message names a `network-interface`: AWS then also asks for the right on the
  interface of the host. The host policy leaves it out, because it would let the keys move the address onto any host of
  the account. The owner decides. After any failed creation the backup bucket and its key are left over (section 8).
- **When it fails** at `BackupKmsKey` and the message names `kms:EnableKeyRotation`: the right depends on the tag of the key, and AWS says that a
  tag can take up to five minutes to count. The owner takes the condition out of the statement `RotateKeys`, publishes the host
  policy, and puts it back when the stack exists.

### 2.1 Change the stack later

With the tool, `stack host` always keeps the image of the running host, and stops when the plan would remove or replace the host, its data volume or the
backups. `replace-host` is the way to a new host on purpose:

```powershell
.venv\Scripts\python.exe -m deploy.aws stack host --plan
.venv\Scripts\python.exe -m deploy.aws replace-host --plan
```

**Never change `EnvironmentName` of an existing stack.** The host keeps the old value: UserData writes the name of the settings file into the nightly
audit check once, when the host is made, so the check would go on with the staging file. A pilot with real users gets a new stack after the
teardown of the old one (section 8).

By hand:

**Never update it without `PinnedAmiId`.** CloudFormation looks up the newest Amazon image at every update, also with
`UsePreviousValue=true`. A newer image replaces the host: the new one starts empty, and the update fails because the old
one still holds the data volume. So give the image of the running host, and look at the plan before it runs. When the line `echo` shows no image, stop.

```bash
INSTANCE=$(aws cloudformation describe-stacks --stack-name solace-staging \
  --profile "$PROFILE" --region us-east-1 \
  --query "Stacks[0].Outputs[?OutputKey=='InstanceId'].OutputValue" --output text)
AMI=$(aws ec2 describe-instances --instance-ids "$INSTANCE" --profile "$PROFILE" --region us-east-1 \
  --query "Reservations[0].Instances[0].ImageId" --output text)
echo "the image of the running host: $AMI"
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
  and starts the host, so its secrets are gone (section 6.5). Before it, silence the watcher and stop the services in order, as for a release.
- **A new host on purpose** (a new image, another size of the root disk): with `COMPOSE_ENV_FILES` and `COMPOSE_FILE` set as in section
  6.5, make sure that `docker compose run --rm --quiet-build backup status` exits 0 and says `s3`, silence the watcher (section 3.1),
  [stop the services in order](../../docs/runbooks/deploy.md#stop-the-services-in-order) and read what they said, because the logs do not come along, and then
  stop the stack and the host as in section 8. Then detach the data volume, because CloudFormation attaches it to the new host before it
  lets the old one go: `aws ec2 detach-volume --volume-id "$VOLUME" --profile "$PROFILE" --region us-east-1`, with the volume id that the block of section 8
has shown. Keep the `SubnetId`: in
  another zone the volume would be replaced by an empty one. The plan then shows `Instance` with `True` and `DataVolume` with
  `Conditional`. The new host gets the same address and mounts the volume as it is, but the code, the settings
  and the secrets were on the old root disk and in memory. So do sections 5 and 6 again (steps 10 and 11 of the order), and when all three alarms of the watcher
  say `OK`, switch the watcher on again (section 3.1). Repeat the alarm check of section 4, because the alarms now watch another instance.
  Nobody has tried this on AWS yet, so practise it before real users come.

## 3. The watcher outside the host, and the budget

The stack `solace-staging-watch` does two things:

- **Three alarms** on the heartbeat that the host sends every five minutes: `AlertPathOk` (Prometheus and Alertmanager work), `MailRelayOk` (both mail
  relays accept the login) and `EdgeOk` (the API and the login answer under their public names). A bad heartbeat raises the alarm after about 15 minutes. When the
  heartbeat stays away, CloudWatch first looks further back for data, so that can take
  about 25 minutes ([AWS: missing data](https://docs.aws.amazon.com/AmazonCloudWatch/latest/monitoring/alarms-and-missing-data.html)). The
  mails go through SNS, not through the relays that are watched.
- **The budget**: a mail at 80 and at 100 percent of `MonthlyBudgetUsd`, 200 by default, for the whole account. The host around the clock costs about
  157 USD a month (list prices of December 2026: `m5.xlarge` 140, 160 GB of disk 13, the address 4), without snapshots, traffic and model calls.
  It only warns and stops nothing.

It runs with the admin profile, because a budget in CloudFormation needs rights that the grant leaves out:

```powershell
.venv\Scripts\python.exe -m deploy.aws stack watch --plan
.venv\Scripts\python.exe -m deploy.aws stack watch --execute <change set>
```

By hand:

```bash
aws cloudformation create-stack --stack-name solace-staging-watch --template-body file://solace-staging-watch.yaml \
  --parameters ParameterKey=OnCallEmail,ParameterValue=<ON_CALL_EMAIL> --tags Key=Project,Value=solace-staging \
  --profile "$ADMIN" --region us-east-1
```

- It has an SNS topic of its own, so **a second mail wants to be confirmed**. Until then none of the three alarms reaches anybody.
- Make it right after the host. No heartbeat comes before the first start of the stack, so each alarm goes to `ALARM` and mails at most once. That is
  expected, and `status` says so. After the first start all three must say `OK`; only from then on does the watcher watch.
- It stays when the host is replaced or its stack is made again: the alarms go by the name of the stack, not by the host.
- For another mailbox, delete this stack and create it again. AWS cannot change the mails of a budget. The tool stops there and shows the command.

### 3.1 Silence the watcher for a planned stop

An alarm mails once, when it changes its state, and never again while it stays there. So a stopped host does not mail for ever: three mails, and three more at the next
stop. To keep even those away from the person on call, switch the mails off **before** a planned stop. In PowerShell, with your admin profile, each line
as one line:

```powershell
aws cloudwatch disable-alarm-actions --alarm-names solace-staging-watch-alert-path solace-staging-watch-mail-relay solace-staging-watch-edge --profile <ADMIN_PROFILE> --region us-east-1
```

`status` of the tool names alarms whose mails are off, with the command that switches them on. **From now on nobody is told when the alert path breaks.** So after the start, look until all three say `OK`, which can take about 15 minutes, and switch the mails on again:

```powershell
aws cloudwatch describe-alarms --alarm-name-prefix solace-staging-watch- --query "MetricAlarms[].[AlarmName,StateValue,ActionsEnabled]" --output table --profile <ADMIN_PROFILE> --region us-east-1
aws cloudwatch enable-alarm-actions --alarm-names solace-staging-watch-alert-path solace-staging-watch-mail-relay solace-staging-watch-edge --profile <ADMIN_PROFILE> --region us-east-1
```

Only when all three say `OK`: an alarm that is still in `ALARM` when its mails come back has nothing to change to, and stays silent. Then run the `describe-alarms` line again.
It must show `OK` and `True` three times. For a host that stays down for good, such as after the teardown, leave the mails off or delete the stack.

## 4. Open a shell on the host (SSM, no SSH)

The AWS CLI needs the Session Manager plugin for this
([installer for Windows](https://docs.aws.amazon.com/systems-manager/latest/userguide/install-plugin-windows.html)); `session-manager-plugin --version` shows
that it is there. AWS supports it in PowerShell and in the Command shell only, so do not open a session from Git Bash. The tool finds the
host by itself, and stops when the sessions are logged (section 6.2):

```powershell
.venv\Scripts\python.exe -m deploy.aws session
```

By hand (on Windows run the last line in PowerShell, with the values put in):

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
Every alarm must say `OK`; those of the watcher, `solace-staging-watch-*`, only after the first start of the stack (section 3). If `MemoryAlarm`, `RootDiskAlarm`, `DataDiskAlarm` (80 percent), `DataDiskHighAlarm` (90) or `DataDiskFullAlarm` (95) still says `ALARM` after 15 minutes, its measurements do not
arrive or the limit is really passed. Nobody gets another mail about it, so a full disk would go unnoticed. On the host, read
`/opt/aws/amazon-cloudwatch-agent/logs/amazon-cloudwatch-agent.log`, and compare with `df -h / /var/lib/docker` and `free -m`. Do not go
on before all are `OK`.

## 5. Ship the code

The host gets the exact tree of a commit or a checkpoint as an archive, through the artifact bucket. It never gets a clone, a token
or git data. With the tool, which makes the checks of this section, unpacks on the host and also brings the settings file of section 6.1:

```powershell
.venv\Scripts\python.exe -m deploy.aws preflight --for ship
.venv\Scripts\python.exe -m deploy.aws ship --rev <commit>
.venv\Scripts\python.exe -m deploy.aws ship --rev <commit> --apply
```

By hand, on the workstation, in the repository root. `TREE` is the id of the commit or of the checkpoint's tree. The tree must hold the encrypted file
`deploy/secrets/staging.sops.yaml` ([secrets runbook](../../docs/runbooks/secrets.md)). The check also wants it encrypted to
the deploy key of `deploy/secrets/.sops.yaml`, to every custodian of `deploy/secrets/escrow-recipients.txt` and to nobody else; **while the owner has not filled that list, it fails and nothing can be
shipped** ("Escrow" in the same runbook). For a production host write `production` in place of `staging` in the line `FILE=` and after `--env`, and
nowhere else: the stack is called `solace-staging` there too.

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

On the host, as root, one script does sections 6.2 to 6.6. `unlock` asks for the age key, renders the secrets and destroys the key. `first-start` starts the
stack and stops when old crisis events wait. `check` shows whether everything works. **Do section 6.2's look at the session log first**; `session` has done it for you.

```bash
bash /opt/solace/deploy/host/solace-host.sh unlock
bash /opt/solace/deploy/host/solace-host.sh first-start
bash /opt/solace/deploy/host/solace-host.sh check
```

The sections below say what it does, and are the way by hand. The script finds the name of the environment itself. In the blocks below, **on a production host
write `production` in place of `staging`**, in every line.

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
  checks whether the people behind them were helped. When they may be sent, `solace-host.sh first-start --events-decided` goes on. On an empty
  database there is no such table.
- **Who watches the watcher.** Nothing on this host can tell you that Prometheus, Alertmanager or the mail relay stopped. The stack
  `solace-staging-watch` does it from outside the stack (section 3), when its mail is confirmed, the heartbeat of the host runs
  (`first-start` installs it) and its three alarms say `OK`. Before real users come, do [the proof of the watcher](../../docs/runbooks/deploy.md#prove-that-the-watcher-works).

### 6.5 Start

```bash
cd /opt/solace
export COMPOSE_ENV_FILES=/etc/solace/staging.env
export COMPOSE_FILE=docker-compose.yml:docker-compose.prod.yml:docker-compose.observability.yml:docker-compose.backup.yml
export SOLACE_IMAGE_TAG=<PRESENT_TAG>
docker compose build
```

After a reboot, or when only a secret or a setting has changed, the images are on the host already: leave the build out. The start then asks no
registry, and one that does not answer cannot keep the crisis path down.

`<PRESENT_TAG>` is the `SOLACE_IMAGE_TAG`, in both blocks: at the first start or for a new release the tag that you give it ([Upgrade](../../docs/runbooks/deploy.md#upgrade)),
and otherwise the one of the release that ran. `docker compose images` shows it, also after a reboot. **Never leave the line out:** compose
then takes the tag `dev`, and an old release that was once built under that name starts, becomes healthy, and nothing says so. `No such image`
means that nothing was built with this tag: check it, or build.

**Does the stack run already** (a new release, a changed secret or setting)? Then first
[silence the watcher](#31-silence-the-watcher-for-a-planned-stop) (section 3.1) and
[stop the services in order](../../docs/runbooks/deploy.md#stop-the-services-in-order), after the build: the next command stops the
database before the services, and a crisis of that moment would be lost without a trace. On the first start and after a reboot nothing
runs, so go on. A release gate must not run on the host either: `first-start` looks for one, and by hand you look yourself
([When a gate was cut off](../../docs/runbooks/deploy.md#when-a-gate-was-cut-off), the first block), and remove what an earlier one left.

```bash
cd /opt/solace
export COMPOSE_ENV_FILES=/etc/solace/staging.env
export COMPOSE_FILE=docker-compose.yml:docker-compose.prod.yml:docker-compose.observability.yml:docker-compose.backup.yml
export SOLACE_IMAGE_TAG=<PRESENT_TAG>
docker compose up -d --force-recreate --no-build
docker compose ps -a
```
The column `IMAGE` must show your tag for every `solace/` image. Every service must become `healthy` (`pg-backup` too), and `migrate` must show `Exited (0)`: it applies the migrations on every start.
**Did you silence the watcher?** Then, when its three alarms say `OK`, switch the watcher on again (section 3.1). Until then nobody hears of a dead alert path.

After a minute `docker compose run --rm --quiet-build backup status` must exit 0 and say `backup_target=s3`. The copy to a real bucket has not been
proved yet: after the first start do one restore from the bucket ([backup runbook](../../docs/runbooks/backup-restore.md), "Restore on a new host",
into a new directory and as a drill: `solace-host.sh drill` does it), and write the target into the drill report. Always use `--force-recreate` after a render, and stop the services in order before it. A plain `up -d` does not see that a file changed and keeps the old secrets.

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

First silence the watcher (section 3.1): the heartbeat ends with the stack. When people use the stack,
[stop the services in order](../../docs/runbooks/deploy.md#stop-the-services-in-order) and read what they said. Then stop everything, on the host. The backup agent ships its last
files, and a volume that is still mounted cannot be detached.
Without the two exports compose does not know the backup agent and leaves it running, without an error. On a production host write `production.env` in place of
`staging.env`:
```bash
cd /opt/solace
export COMPOSE_ENV_FILES=/etc/solace/staging.env
export COMPOSE_FILE=docker-compose.yml:docker-compose.prod.yml:docker-compose.observability.yml:docker-compose.backup.yml
docker compose stop && docker compose ps -a
docker compose logs --tail 10 pg-backup
```
`pg-backup` must be listed as `Exited (0)`, and its last lines must end with `the spool is empty` and hold no `error:`. Otherwise the last
changes are not in the bucket: find the cause, start `postgres` and `pg-backup` again (`docker compose up -d postgres pg-backup`) and repeat the stop.

Then, on the workstation, stop the instance and note the id of the data volume, which begins with `vol-`. The memory and disk alarms mail once.
```bash
INSTANCE=$(aws cloudformation describe-stacks --stack-name solace-staging \
  --profile "$PROFILE" --region us-east-1 \
  --query "Stacks[0].Outputs[?OutputKey=='InstanceId'].OutputValue" --output text) &&
aws ec2 stop-instances --instance-ids "$INSTANCE" --profile "$PROFILE" --region us-east-1 &&
aws ec2 wait instance-stopped --instance-ids "$INSTANCE" --profile "$PROFILE" --region us-east-1 &&
aws cloudformation describe-stack-resource --stack-name solace-staging --logical-resource-id DataVolume \
  --profile "$PROFILE" --region us-east-1 --query StackResourceDetail.PhysicalResourceId --output text &&
echo "the host is stopped"
```
**Go on only when the last line says `the host is stopped`.** Otherwise the message above names the reason; repeat the block when it is gone. Then delete the
stack. This cannot be taken back:
```bash
aws cloudformation delete-stack --stack-name solace-staging --profile "$PROFILE" --region us-east-1 &&
aws cloudformation wait stack-delete-complete --stack-name solace-staging --profile "$PROFILE" --region us-east-1 &&
echo "the stack is gone"
```
When it ends without `the stack is gone`, open the stack in the AWS console under CloudFormation, "Events". While it says `DELETE_IN_PROGRESS`, wait. `DELETE_FAILED`
names what could not be deleted and why: remove that cause, then type the block again. Never use a forced deletion there: it leaves things behind that nobody sees any more.

The stacks `solace-staging-watch` (budget and silent alarms) and `solace-mail` stay for the next host. When that one runs and the
three alarms say `OK`, switch its mails on again (section 3.1). When no host follows, delete them with the
admin profile, first the access keys of `solace-staging-mail-sender`, because AWS keeps a user that has one.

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

Then look at the snapshots, the keys, the alarms, the mail addresses of the alarms, the DNS records, the mail identity and the budget:
```bash
aws ec2 describe-snapshots --owner-ids self --profile "$ADMIN" --region us-east-1 --output table \
  --query "Snapshots[].[SnapshotId,VolumeId,StartTime]"
for key in $(aws kms list-keys --profile "$ADMIN" --region us-east-1 --query "Keys[].KeyId" --output text); do
  aws kms describe-key --key-id "$key" --profile "$ADMIN" --region us-east-1 \
    --query "KeyMetadata.[KeyId,KeyManager,KeyState,Description]" --output text
  aws kms get-key-policy --key-id "$key" --policy-name default --profile "$ADMIN" --region us-east-1 --output text
done
aws cloudwatch describe-alarms --profile "$ADMIN" --region us-east-1 --output table \
  --query "MetricAlarms[].[AlarmName,ActionsEnabled,join(' ',AlarmActions)]"
aws sns list-subscriptions --profile "$ADMIN" --region us-east-1 --output table \
  --query "Subscriptions[].[TopicArn,Protocol,Endpoint]"
ZONE_ID=the-zone-of-the-domain
aws route53 list-resource-record-sets --hosted-zone-id "$ZONE_ID" --profile "$ADMIN" --output table \
  --query "ResourceRecordSets[?Type=='A'].[Name,ResourceRecords[0].Value]"
DOMAIN=the-domain-of-the-mails
aws sesv2 get-email-identity --email-identity "$DOMAIN" --profile "$ADMIN" --region us-east-1 --output text \
  --query "[VerifiedForSendingStatus,DkimAttributes.Status]"
aws budgets describe-budgets --account-id 253025918446 --profile "$ADMIN" --region us-east-1 --output table \
  --query "Budgets[].[BudgetName,BudgetLimit.Amount]"
```
Expected: only snapshots that you know (each holds a database; delete it as above); for each key with the manager `CUSTOMER`, a policy
that names only this account's `root`; no alarm that reboots an instance of other work, and the three `solace-staging-watch-*` alarms with their topic and `True`, unless you
silenced them yourself; no mail address that you do not know, and your own for the watcher; and A records
that point only at your hosts. A record that points elsewhere sends the users to somebody else, so correct it first.

For the mail identity, `True` and `SUCCESS`. With an error or anything else no crisis mail leaves: delete the stack `solace-mail` (first the access keys of its user) and make
it again, with its DNS records and a new SMTP login (section 0.3). The budget `solace-staging-watch-monthly` must be there with your amount. This list does not show
who gets its mails, so after a leak delete the stack `solace-staging-watch` and create it again (section 3).

Also left can be stacks, security groups, instance profiles, budgets, SES identities, empty volumes, Elastic IP addresses (each
costs money until it is released), alarm topics and the service-linked role of the alarms. They give nobody
access.
