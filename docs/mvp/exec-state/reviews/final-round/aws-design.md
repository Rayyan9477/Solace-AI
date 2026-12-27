# AWS groundwork for the first real run: defects, design, owner order (tree w4rnd, 05d9c47)

I only read files. I ran nothing, opened no `.env` file and used no network. Paths are relative to `the repository root`. "Unverified" marks AWS, Windows or price facts from my own knowledge.

## (a) Defects in present files, most important first

**Stop the first run**

1. **The grant blocks cannot run in Git Bash on Windows.**
   - Where: `infrastructure/aws-staging/DEPLOY.md:190, 267, 293, 545`.
   - Proof: the heredoc writes to the shell's `/tmp`, then the native `aws.exe` gets `file:///tmp/...`, which is another path on Windows. WS-03.8-report.md:174 and 209 say Git Bash was never tried. (Path behaviour unverified.)
   - Fix: the policies become files, and a Python tool replaces the shell blocks.
2. **The SOPS shell fails on Windows, and so does the escrow export.**
   - Where: `docs/runbooks/secrets.md:124-128, 231-235, 272-274`.
   - Proof:
     - Git Bash rewrites `-v "$PWD:/src"`.
     - Docker Desktop shows Windows mounts as mode 0777. `deploy/render_secrets.py:133` and `deploy/key_escrow.py:170` refuse a key that others can read, and `key_escrow.py:166` uses the first check. (Mount behaviour unverified.)
   - Fix: the tool starts the container itself (`secrets-shell`) and copies the key into a tmpfs with mode 0400.
3. **The Session Manager plugin is never mentioned.**
   - Where: `DEPLOY.md:548-555`, `docs/runbooks/deploy.md:12-16`. A search of the docs finds no mention.
   - Without the plugin, `aws ssm start-session` does not work.
   - Fix: name it as a prerequisite and check it in the preflight.
4. **DKIM and SMTP cannot be done with the documented grant.**
   - Where: `DEPLOY.md:385-389`.
   - Proof: DKIM needs CNAME records, but the host policy allows only `A` (`solace-staging-deployer-host-policy.json:222-226`). No policy grants `ses:PutAccountDetails` or creating an IAM user.
   - Fix: a mail stack that the admin profile deploys.

**Wrong or unsafe result**

5. **The release gate tests other images than the ones it builds and probes.**
   - Where: `scripts/test/release_gate.py:232-248`.
   - Proof:
     - It builds with `--tag gate-<rev7>` but never exports `SOLACE_IMAGE_TAG`. The runner keeps that variable on purpose (`:400`).
     - The e2e stack therefore runs `up --build` as `solace/*:dev` (`src/solace_testing/e2e.py:162, 1067`).
     - `dev` is also the tag of the staging stack, because DEPLOY.md 6.5 sets none. The gate moves those tags.
   - Fix: add `export SOLACE_IMAGE_TAG=gate-<rev7>` before the build.
6. **Memory: two strict stacks do not fit on the host.**
   - Proof: the limits in the prod, observability and backup files add up to 15,104 MiB (14.75 GiB), without weaviate and migrate. m5.xlarge has 16 GiB and `MemoryAlarm` fires at 90 percent. `solace-staging.yaml:43` still allows m5.large with 8 GiB.
   - Fix: the gate refuses to start while compose project `solace` has running containers, and the tool refuses m5.large.
7. **The budget warns nobody and is too low.**
   - Where: `DEPLOY.md:539-545`.
   - Proof: `create-budget` has no notification, and the limit is 50 USD. m5.xlarge around the clock is about 140 USD a month, about 155 USD with disks and address (unverified).
   - Fix: a budget in CloudFormation with a mail at 80 and 100 percent, default 200 USD.
8. **Bedrock: enabling access may not be enough.**
   - Where: `DEPLOY.md:382`.
   - The first call to an Anthropic model may need the use-case form and Marketplace rights, which the host role lacks (unverified).
   - Fix: one synthetic call with the admin profile (`models --try`).
9. **`EnvironmentName=production` on the existing stack does not reach the host.**
   - Proof: `solace-staging.yaml:596` writes `/etc/solace/${EnvironmentName}.env` into the audit unit from UserData, which runs once (`DEPLOY.md:528`). The nightly audit check would keep reading the staging file.
   - Fix: the pilot gets a new stack after the teardown. The tool refuses to change this parameter.
10. **The gate preflight needs a right that no policy file grants.**
    - Where: `release_gate.py:157` calls `iam:SimulatePrincipalPolicy`. `DEPLOY.md:409` relies on "existing IAM read-only access".
    - Without the right it exits 3.
    - Fix: allow it for the user's own ARN in the host policy. By my hand count that file has about 900 characters left and the deployer policy under 200; the existing test measures both.
11. **No script can produce the off-host drill evidence of `PRR.md:41`.**
    - Proof:
      - `scripts/test/restore_drill.py:326-332` refuses everything but an e2e stack.
      - `pg-restore` reads only the local directory.
      - `backup_target=s3` only shows that a setting is present (`deploy/backup/solace-backup-cli.sh:59`).
    - Fix: a host drill that restores from the bucket.

**Small**

12. **`jaeger.<DOMAIN>` has no DNS record.** `Caddyfile:205` serves it, but `solace-staging.yaml:644-682` and `DEPLOY.md:486` have four names. Caddy will ask for a certificate again and again without success. Fix: add `DnsJaeger`.
13. **`docs/release/PRR.md:97` says the gate waits for X-07. It does not.** `host_commands` uses no SOPS file. The gate can run right after the host exists.
14. **`docs/mvp/OPEN-ITEMS.md:11` (X-01) names one policy and the old PDF.** Four documents are needed, and `DEPLOY.md:13` says not to follow the PDF.
15. **UDP 443 is open for nothing.** See `solace-staging.yaml:429-433`. `Caddyfile:49` serves h1 and h2 only, and compose publishes TCP only.

**Checked, no defect found**
- UserData size (a test limits it) and policy sizes (a test limits them to 6,144).
- Line endings of the archive.
- The boundary against the role policies.
- The order of address, volume and downloads.
- The way out for `pg-backup` (its network is not internal).

**Open until the first run**
- Whether the image's `gnupg2-minimal` is enough for the gpg tests. A missing `gpg` skips them, and that fails the gate.
- The vCPU quota.
- Whether two gate runs fit into 8 hours.
- Whether IAM users may use billing.

## (b) Design: three tasks without shared files

**Decisions**
- **Grant as a stack.** The four JSON files are the one source. The tool builds a stack `solace-grant` from them (`AWS::IAM::ManagedPolicy`, attached to the existing user). That gives change sets and no policy-version limit. DEPLOY.md keeps the manual way with `file://<name>.json`.
- **Stack names.** `solace-grant` and `solace-mail` lie outside the deployer's `solace-staging*` pattern. `solace-staging-watch` lies inside it.
- **Watcher.** The host sends a heartbeat metric every 5 minutes. A CloudWatch alarm treats missing data as an alarm and mails through SNS, not through the SMTP relays. It needs no new right: the role, the boundary and the deployer already allow the namespace `SolaceStaging` and the alarm names.
- **No CloudTrail trail and no S3 access logs.** No decision, runbook or PRR box needs them. Event history keeps management events for 90 days (unverified).

### Task 1: templates, policies, runbook

**Goal:** every AWS object is in a file, and defects 1, 3, 4, 7, 10 and 12-15 are fixed.

**Create**
- `infrastructure/aws-staging/solace-staging-boundary.json` and `solace-staging-roles-policy.json`: the heredocs, unchanged.
- `infrastructure/aws-staging/solace-mail.yaml`:
  - SES identity with DKIM; three CNAME records when a hosted zone is given, otherwise as outputs.
  - IAM user `solace-staging-mail-sender` with only `ses:SendRawEmail`, limited by `ses:FromAddress`. Resource `identity/*`, because in the sandbox SES also checks the recipient's identity (unverified).
  - No access key in the template.
- `infrastructure/aws-staging/solace-staging-watch.yaml`:
  - Alarms `AlertPathOk`, `MailRelayOk` and `EdgeOk`: below 1 or missing for 15 minutes, dimension `Stack`, so a new host changes nothing.
  - The budget with its mails.
- `tests/deploy/test_aws_side_templates.py`.

**Change**
- `solace-staging.yaml`, `solace-staging-deployer-host-policy.json`, `DEPLOY.md`.
- `docs/release/PRR.md`, `docs/mvp/OPEN-ITEMS.md`, `docs/runbooks/secrets.md`, `docs/runbooks/deploy.md`.
- `scripts/ci/iac_lint.py`: cfn-lint on all three templates; cfn-guard as now.
- `tests/deploy/test_d25_aws_access.py`: `_runbook_policy` reads the files; `SCOPES` gets the new statement.
- `tests/deploy/test_mvp_043_cfn_template.py`, `test_mvp_352_deploy_runbook.py`, `test_mvp_242_docs_truth.py`, `tests/build/test_mvp_043_iac_lint_stage.py`.

**Command:** `python scripts/ci/iac_lint.py`

**Tests**
- DEPLOY.md holds no policy heredoc and names the four files.
- Every document is at most 6,144 characters.
- An offline evaluator checks a list of (action, ARN, context) for each documented command and each resource type against the policies. It includes the denials of DEPLOY.md 0.2.
- Every Caddy site has a record.
- No `AWS::IAM::AccessKey` anywhere, and ASCII only.

**Owner:** nothing.

### Task 2: the owner's tool

**Goal:** one settings file, a few commands, plain results. Python and boto3 (1.40.61, in the lock), called from PowerShell.

**Create**
- `deploy/aws/__init__.py`, `__main__.py`, `settings.py`, `stacks.py`, `preflight.py`, `ship.py`, `sops_shell.py`.
- `infrastructure/aws-staging/owner-settings.example.yaml`.
- `tests/scripts/test_aws_setup.py`, `tests/scripts/test_aws_preflight.py`.

**Settings** live outside the repository: `~/solace-release/owner-settings.yaml`. Unknown keys and names that look like secrets are refused. They hold:
- both profile names, environment, domain, zone, subnet, instance type;
- the mail addresses, the alert relay's host and login name;
- model id and ARNs, origins, budget.

**Commands**
```
.venv\Scripts\python.exe -m deploy.aws init
.venv\Scripts\python.exe -m deploy.aws preflight [--for grant|mail|host|gate|ship|start|pilot]
.venv\Scripts\python.exe -m deploy.aws stack grant|mail|host|watch [--plan | --execute CHANGE_SET]
.venv\Scripts\python.exe -m deploy.aws check-grant
.venv\Scripts\python.exe -m deploy.aws models [--profile-id ID] [--try ID --apply]
.venv\Scripts\python.exe -m deploy.aws secrets-shell
.venv\Scripts\python.exe -m deploy.aws smtp-credentials [--apply]
.venv\Scripts\python.exe -m deploy.aws ship --rev COMMIT [--apply]
.venv\Scripts\python.exe -m deploy.aws session
.venv\Scripts\python.exe -m deploy.aws status
.venv\Scripts\python.exe -m deploy.aws replace-host [--plan | --execute CHANGE_SET]
```

**Behaviour**
- **Dry by default.** Without a flag it only prints the calls, with mail addresses masked. `--plan` creates a change set and shows it. `--execute` takes only the change set that was shown.
- **Refusals:** another account than 253025918446, another region than us-east-1, a custom endpoint, m5.large, a changed `EnvironmentName`.
- **`stack host`:** always pins the running image. It stops when `Instance`, `DataVolume`, `BackupBucket` or `BackupKmsKey` would be removed or replaced. It explains `ROLLBACK_COMPLETE` in words.
- **`stack grant`:** first looks for older roles by ARN, puts the zone id into the host policy, and shows the vCPU quota. `check-grant` runs the table of DEPLOY.md 0.2.
- **`smtp-credentials`:**
  - Creates the key in memory and derives the SMTP password.
  - Pipes both values over stdin into `sops set --value-stdin` in the tools container. Nothing goes to an argument, the screen or a disk.
  - If that fails, it switches the new key off and says so.
- **`ship`:**
  - Runs the present check and tree comparison, then archive, upload and unpack with the checksum on the host.
  - Builds the environment's settings file from the owner settings and the stack outputs, scans it with `scan_env_file`, and sends it through `artifacts/`, not as a command parameter.
- **`session`:** stops when Session Manager logging is on.
- **`replace-host`:** wants the host stopped, detaches the volume, and allows only `Instance` to be replaced.
- **`preflight`:** one line per point: `ready` or `missing`, what to do, the X item and the PRR.md box that it helps to prove. It never ticks a box. Examples:
  - `missing: two public age keys in escrow-recipients.txt (X-07)`
  - `missing: SNS mail not confirmed`
  - `SES still in the sandbox: only verified mailboxes get mail (X-03)`

**Tests**
- botocore `Stubber` on every client, as in `tests/e2e/test_release_gate.py`. A dry run may make no write call.
- cfn-lint on the assembled grant template, and Task 1's evaluator on every call the tool can make.
- The SMTP derivation against a synthetic vector, and a sentinel secret that must not appear in output, arguments or files.
- The settings file has the names of the STAGING-BRINGUP block plus the three backup lines, and passes the scan.
- Paths with spaces and drive letters, and CRLF input.

**Owner:** fills in the settings, reads each plan, types the commands.

### Task 3: the host side and the gate

**Goal:** on the host the owner pastes one key and runs one script. Fixes defects 5, 6 and 11.

**Create**
- `deploy/host/solace-host.sh`, `deploy/host/heartbeat.py`, `deploy/host/solace-heartbeat.service`, `deploy/host/solace-heartbeat.timer`.
- `tests/deploy/test_host_scripts.py`.

**Change:** `scripts/test/release_gate.py`, `tests/e2e/test_release_gate.py`, `docs/runbooks/alerting.md`, `docs/runbooks/backup-restore.md`.

**Commands on the host, as root**
```
bash /opt/solace/deploy/host/solace-host.sh unlock        # paste the key, render, destroy the key
bash /opt/solace/deploy/host/solace-host.sh first-start
bash /opt/solace/deploy/host/solace-host.sh check
bash /opt/solace/deploy/host/solace-host.sh drill
```

**Behaviour**
- **`unlock`:** the blocks of DEPLOY.md 6.2 and 6.3. A test keeps both texts equal.
- **`first-start`:**
  - Refuses when the stack runs, and points to "Stop the services in order".
  - Makes the backup directory, starts Postgres, and stops when crisis events wait.
  - Builds, starts, waits for `healthy`, runs the audit check, and installs the heartbeat timer.
- **`drill`:**
  - Copies the bucket into a new directory and restores as project `solace-drill` with `BACKUP_TARGET_DIR` from the shell.
  - Compares the newest audit row and the counts, and prints a JSON report with target, RPO and RTO.
  - Removes only what it made.
- **`heartbeat.py`** (standard library, Python 3.9, the image's `python3`):
  - `AlertPathOk`: Prometheus evaluated its rules in the last 2 minutes and reaches Alertmanager's `/-/ready`.
  - `MailRelayOk`: login to both relays without sending, and Alertmanager's count of failed mails does not rise.
  - `EdgeOk`: `https://api.<DOMAIN>/live` and `https://auth.<DOMAIN>/live` answer.
  - It sends 0 or 1, never a text.
- **Gate:** exports the tag, and refuses while project `solace` runs.

**Tests**
- The scripts with recorders for `docker` and `aws`, as the UserData tests do now.
- One run in a pinned Amazon Linux 2023 container.
- The heartbeat against small local HTTP and SMTP servers, with each check failing once.
- The drill against real Postgres, with a directory in place of the bucket.

**Owner:** pastes the key, reads the results.

**Dispatch:** Tasks 1 and 2 can run together once the file and stack names above are fixed. Tasks 1 and 3 share the suite `tests/deploy`, so 3 follows 1. Tasks 2 and 3 have no common key.

## (c) Order for the owner

| # | Step | Needs |
|---|---|---|
| 1 | Install AWS CLI v2, the Session Manager plugin and Docker Desktop; build the `.venv` | the Windows machine |
| 2 | `init`, fill in the settings, `preflight` | domain, zone, subnet, mailboxes; a second mail provider for alerts (D-12) |
| 3 | `stack grant` (plan, execute), then `check-grant` | admin profile (X-01) |
| 4 | `stack mail`; request SES production access in the console | admin profile, DNS (X-03) |
| 5 | `models`, choose one, `models --try` | admin profile, model access (X-08) |
| 6 | `stack host` (plan, execute); confirm the SNS mail; `status` until every alarm except those of `watch` is `OK` | steps 3 and 5 |
| 7 | `.\scripts\test\release_gate.ps1 -Rev <commit> -Environment production` | step 6 only, no secrets; the workstation must not sleep (limit 8 hours) |
| 8 | Two custodians make their keys; environment key and SOPS file in `secrets-shell`; then `smtp-credentials` | X-07, step 4, login of the alert relay |
| 9 | Commit the encrypted file, `preflight --for ship`, `ship` | steps 6 and 8 |
| 10 | `session`, then `unlock` and `first-start` | the age key, DNS that works |
| 11 | `stack watch`; stop Alertmanager once and wait for the mail | step 10 |
| 12 | Test alert, test clinicians, test page | in the sandbox: verified mailboxes |
| 13 | `drill`; then `replace-host`, one secret rotation and one rollback | synthetic data only |
| 14 | Teardown (DEPLOY.md section 8), then steps 6 and 8-12 with `environment: production`, its own keys and new values | the gate passed for the commit that goes live |
| 15 | `preflight --for pilot`, tick PRR.md with the evidence, admit the named users | X-05, X-06, cohort list, SES production access |

If the fixes of steps 8-13 change the commit, repeat step 7 for the new one with the staging stack stopped in order.

**Three choices are the owner's**
- Who the two custodians are.
- Which second mail provider carries the alerts.
- Whether the pilot gets a fresh stack. I recommend it because of defect 9, and because no synthetic data then stays in the pilot database.

