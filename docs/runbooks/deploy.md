# Deploy runbook

The order of work on a strict host (staging or production): bring-up, upgrade, rollback, teardown and the release gate.
The commands of the AWS host are in [DEPLOY.md](../../infrastructure/aws-staging/DEPLOY.md), and the settings and health
checks of any strict host in [STAGING-BRINGUP.md](../STAGING-BRINGUP.md). None of this has run on AWS yet. What has to be
true before real users is the [readiness review](../release/PRR.md).

Open a shell on the AWS host through Session Manager (no SSH), with the id of the instance from DEPLOY.md section 4:

```bash
aws ssm start-session --target "$INSTANCE" --profile "$PROFILE" --region us-east-1
```

Every `docker compose` command below runs as root in `/opt/solace`, with these two set:

```bash
export COMPOSE_ENV_FILES=/etc/solace/staging.env
export COMPOSE_FILE=docker-compose.yml:docker-compose.prod.yml:docker-compose.observability.yml:docker-compose.backup.yml
```

**Start every block with its `cd /opt/solace`, also when the prompt already says so.** An upgrade and a rollback rename that
directory. A shell that was in it stays in the renamed one (`/opt/solace.old`), and compose there builds the old code and starts
a second, empty project next to the live one.

## Bring-up

1. The stack of the host: DEPLOY.md sections 0 to 4.
2. Ship the code, write the settings file, put the age key in place and render the secrets: DEPLOY.md sections 5 and 6.
3. Start. The `migrate` job applies the migrations; every service must become `healthy`.
4. Send the test alert ([alerting](alerting.md)), provision the clinicians
   ([clinician onboarding](clinician-onboarding.md)) and do one restore drill ([backup and restore](backup-restore.md)).

## Upgrade

Give every release its own image tag, so that the images of the release before stay on the host. `SOLACE_IMAGE_TAG` is
read by compose only. While the services are recreated nobody is paged, so tell the on-call clinical lead first.

1. Before anything changes, take a base backup with the release that runs now. Write its tag down; the first command shows it
   (`dev` when none was ever set).

   ```bash
   cd /opt/solace
   docker compose images
   export SOLACE_IMAGE_TAG=<PRESENT_TAG>
   docker compose run --rm backup backup-now
   ```

2. Ship the new code (DEPLOY.md section 5): the release before stays in `/opt/solace.old`. Render the secrets again if the
   secrets file changed (DEPLOY.md 6.2 and 6.3).
3. Your shell may still be in `/opt/solace.old`, so begin with the `cd`:

   ```bash
   cd /opt/solace
   export SOLACE_IMAGE_TAG=<NEW_TAG>
   docker compose config | head -1
   ```

   It must print `name: solace`. With anything else stop, and look at `pwd -P`. Then build and start in the same shell:

   ```bash
   cd /opt/solace
   docker compose build
   date -u +%Y-%m-%dT%H:%M:%SZ      # write down the time of the first start: a rollback of the database goes back to it
   docker compose up -d --force-recreate
   docker compose ps -a
   ```

   The start applies the migrations. The time from before it is the one value that a rollback after a schema change needs.
   **When you repeat the start, keep the time of the first one**, also with a corrected release: from then on the migration is in the
   database, and a restore to a later time applies it again.

   To correct the code of a release that does not start, do this before you ship again. Shipping replaces `/opt/solace.old`, and
   without this step the faulty release would take the place of the one that a rollback needs:

   ```bash
   test -d /opt/solace.old && rm -rf /opt/solace.failed \
     && mv /opt/solace /opt/solace.failed && mv /opt/solace.old /opt/solace
   ```

   Then go on with step 2, with a new tag. **The corrected release must still contain every migration that an earlier start
   applied, unchanged.** The database already has it (the first command of the rollback shows the last one); without the file the
   `migrate` job stops with `Can't locate revision`, and no service starts. Correct the schema only with a further migration.

   If you give up the correction before you have shipped it, put the directories back first, because the rollback expects them so:

   ```bash
   test ! -e /opt/solace.old && mv /opt/solace /opt/solace.old && mv /opt/solace.failed /opt/solace
   ```

Set the same `SOLACE_IMAGE_TAG` in every later shell, also after a reboot: without it compose takes the tag `dev`.

## Rollback

Tell the on-call clinical lead first: while the stack is down, nobody is paged for a crisis.

1. **Did the release change the database schema?** Migrations are not reversed, and the older release does not start on a newer
   schema. Ask the database for its revision, and the older release for the one it needs:

   ```bash
   cd /opt/solace
   docker compose exec -T postgres psql -U postgres -d solace -tAc "SELECT version_num FROM alembic_version"
   grep "^SCHEMA_HEAD" /opt/solace.old/src/solace_infrastructure/database/schema_check.py
   ```

   The same revision in both: leave step 4 out. Do not compare the files in `migrations/versions` instead: after a corrected
   release they need not show what an earlier start applied. Do not guess either: if Postgres does not answer, get it running first
   (`docker compose logs postgres` names the cause). If the new release itself keeps it from running, go
   [the other way](#when-the-new-release-keeps-postgres-from-starting).

   Two different revisions: do step 4. It loses every change since the upgrade, new crisis episodes included. Save the list of
   the accounts that were erased since then now, while the database still runs ([Choose the point](backup-restore.md#choose-the-point)).
2. Take a backup of the state you are leaving:

   ```bash
   cd /opt/solace
   export SOLACE_IMAGE_TAG=<NEW_TAG>
   docker compose run --rm backup backup-now
   ```

3. Stop, and put the release before back. Never remove the volumes: they hold the database.

   ```bash
   cd /opt/solace
   docker compose down
   test -d /opt/solace.old && rm -rf /opt/solace.failed \
     && mv /opt/solace /opt/solace.failed && mv /opt/solace.old /opt/solace \
     && cp -a /opt/solace.failed/deploy/secrets/. /opt/solace/deploy/secrets/
   ```

   The last command keeps the newer encrypted secrets. **Never render the older file**, also not after a later reboot: it brings back
   values that you may have revoked, and passwords that the database no longer has. The rendered secrets in `/run/secrets` are
   still those of the newer file, so nothing has to be rendered now.
4. **Only after a schema change:** restore the database to the time before the first start of the new release, which you wrote
   down in the upgrade. The time of a repeated start is too late.

   ```bash
   cd /opt/solace
   export SOLACE_IMAGE_TAG=<PREVIOUS_TAG>
   docker compose stop
   docker compose run --rm pg-restore --wipe --target-time <TIME_BEFORE_THE_START>
   ```

   Without `--target-time` the restore goes on to the last change, also with `--backup-id`, and so applies the migration again.
   Then go through [Before the services start again](backup-restore.md#before-the-services-start-again): old crisis events, erased
   accounts, database passwords, revoked tokens. If the restore refuses, the same page explains its message.
5. Start the older release:

   ```bash
   cd /opt/solace
   export SOLACE_IMAGE_TAG=<PREVIOUS_TAG>
   docker compose config | head -1      # name: solace
   docker compose up -d --force-recreate
   docker compose ps -a
   docker compose run --rm backup status
   ```

   After a restore, `status` fails until the agent has made a new base backup. Repeat it until it exits 0.

### When the new release keeps Postgres from starting

Step 1 cannot be answered then. Do step 3 first: it stops the stack and puts the release before back into `/opt/solace`. Then
start only its database, ask it, and take the backup of step 2 and the list of the erased accounts now, before step 4 or 5:

```bash
cd /opt/solace
export SOLACE_IMAGE_TAG=<PREVIOUS_TAG>
docker compose up -d --wait postgres
docker compose exec -T postgres psql -U postgres -d solace -tAc "SELECT version_num FROM alembic_version"
grep "^SCHEMA_HEAD" /opt/solace/src/solace_infrastructure/database/schema_check.py
docker compose run --rm backup backup-now
docker compose exec -T postgres psql -U postgres -d solace -c "SELECT user_id, requested_at FROM erasure_requests ORDER BY requested_at DESC LIMIT 200"
```

The same revision in both: go on with step 5. Two different revisions: go on with step 4, then step 5. If Postgres does not
start with the release before either, the release is not the cause: `docker compose logs postgres` names it. Never remove the
volume.

These steps have not been rehearsed on a host (open in the [readiness review](../release/PRR.md)).

## Teardown

Follow DEPLOY.md section 8. It stops the stack first, so that the backup agent ships its last files, and then keeps the data
volume, the backup bucket and its key. Never give `docker compose down` the option that removes volumes on a host with data.

## Release gate (D-25)

The release gate runs on the AWS staging host from `solace-staging.yaml`, reached through SSM, with the strict production
profile: every suite twice, both green with equal counts.

**Prerequisite, an owner step:** the owner has attached `solace-staging-deployer-policy.json` to the existing IAM user
`MedCodex-Local`, together with the host policy, the role policy and the permissions boundary of DEPLOY.md section 0.1.
If the policy is still not attached when the gate is due, the gate stops for the owner. It never falls back to local Docker
or to another host.

From the operator's workstation:

```powershell
.\scripts\test\release_gate.ps1 -Rev <commit id> -Environment production
```

It runs a read-only preflight first (exit 3 is the stop). Record the commit id and the two run results in the
[readiness review](../release/PRR.md), and only those of a run that ended with `GATE PASSED`. `-Rehearsal` runs on local
Docker and never counts.
