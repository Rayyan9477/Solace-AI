# Deploy runbook

The order of work on a strict host (staging or production): bring-up, upgrade, rollback, teardown and the release gate.
The commands of the AWS host are in [DEPLOY.md](../../infrastructure/aws-staging/DEPLOY.md), and the settings and health
checks of any strict host in [STAGING-BRINGUP.md](../STAGING-BRINGUP.md). None of this has run on AWS yet. What has to be
true before real users is the [readiness review](../release/PRR.md).

The start command in section 3 of [STAGING-BRINGUP.md](../STAGING-BRINGUP.md) and the one at the top of `docker-compose.prod.yml`
are for a stack that does not run. For one that runs, after a render too, first
[stop the services in order](#stop-the-services-in-order): the command alone can lose a crisis.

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

## Stop the services in order

Do this **before every `up -d --force-recreate` of a stack that runs**: an upgrade, a changed secret or a changed setting. That
command alone stops Postgres, Kafka, Loki and Alloy first, while the services still take messages. A crisis that a
service finds in those seconds cannot be stored. The service holds it in memory only, loses it when it stops, and its last log
line goes with the container: nobody is paged, and nothing shows that a person was missed.

From the first stop until every service is healthy again, nobody can write and nobody is paged. Tell the on-call clinical lead
first, and choose a quiet hour.

1. Set the two exports from the top of this page, in the shell that you go on with: without them compose does not know autoheal, Loki
   and Alloy. The database, the broker and the log pipeline must work, because the services store and report what they still hold:

   ```bash
   cd /opt/solace
   docker compose ps postgres kafka loki alloy
   ```

   Postgres and Kafka must be `healthy`, Loki and Alloy `Up`. With anything else go no further: repair that first
   ([alerting](alerting.md#crisiseventpublishfailures), step 5).
2. Stop, and look at what the services said while they stopped. First autoheal, which could start a service again, then Caddy, so
   that nobody can write any more, then the nine services. notification-service comes after the seven that may still send a
   crisis, so that it can page for their last ones, and user-service last, because it knows whom to page. Everything else goes on
   running:

   ```bash
   cd /opt/solace
   STOPPED_FROM=$(date -u +%Y-%m-%dT%H:%M:%SZ)
   docker compose stop autoheal
   docker compose stop caddy
   docker compose stop orchestrator-service therapy-service diagnosis-service safety-service memory-service personality-service analytics-service
   sleep 10      # notification-service takes the last crisis events of the others
   docker compose stop notification-service
   docker compose stop user-service
   docker compose ps -a --format 'table {{.Service}}\t{{.Status}}'
   if SAID=$(docker compose logs --since "$STOPPED_FROM" 2>&1) && [ -n "$SAID" ]; then ALL_READ=yes; else ALL_READ=no; fi
   printf '%s\n' "$SAID" | grep -E '"event": ?"[a-z_]*_(lost|abandoned|retry_full|left_at_stop)"' || [ $ALL_READ = no ] || echo "no line about a loss"
   [ $ALL_READ = yes ] || { echo "THE LOGS COULD NOT BE READ: start nothing"; printf '%s\n' "$SAID" | tail -n 3; }
   ```

3. Read the answer **before** you start anything: the recreate deletes these containers and their logs.

   - `THE LOGS COULD NOT BE READ`: nobody knows whether something was lost, and a line of loss that is shown may not be the only one.
     Start nothing. Repeat the last three commands of step 2, in the same shell, until the logs can be read. If they cannot, search
     for the same words in Loki ([Finding logs](alerting.md#finding-logs)), and tell the clinical lead that somebody may have been
     missed.
   - `no line about a loss`, and the nine services are `Exited` with another number than `(137)`: go on with the start.
   - `safety_crisis_record_lost`, or a line that ends in `_crisis_publish_retry_abandoned` or `_retry_full`: **a person may be in danger,
     and nobody was told.** The `user_id` is in the line. Give it to the on-call clinical lead by phone now, with the time, and
     write both into the incident record. Never put an id into a mail or a ticket. The clinical lead decides who takes over
     ([From a user id to help](alerting.md#from-a-user-id-to-help)).
   - `chat_refused_messages_left_at_stop`: the line names nobody. The query of
     [RefusedMessagesLeftAtStop](alerting.md#refusedmessagesleftatstop) does, and Postgres still runs. Then phone as above.
   - `diagnosis_unread_crises_lost` or `orchestrator_crisis_watches_lost`: the page went its own way, but a conversation forgets that
     its user was in a crisis. The line names nobody. Tell the clinical lead the service, the time and the `count`, and go on.
   - Any other line: no page is lost. Write it down and go on.
   - `Exited (137)`: the service was killed before it had finished, so it wrote no such line. Do step 6 of
     [CrisisEventPublishFailures](alerting.md#crisiseventpublishfailures) for it, before the start.

Events that were stored are safe: they page after the start. Until then nobody is told about them, whether they still wait in the
outbox or were sent to Kafka and not handled. When the start takes more than a few minutes, find out who waits, with the queries for
[a time without a notification container](crisis-escalation.md#when-no-notification-container-runs), and phone the clinical lead. The
third query shows both kinds.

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

   It must print `name: solace`. With anything else stop, and look at `pwd -P`. Then build in the same shell, while the release
   before still runs:

   ```bash
   cd /opt/solace
   docker compose build
   ```

   Now [stop the services in order](#stop-the-services-in-order), and read what they said. Only then start, in the same shell:

   ```bash
   cd /opt/solace
   date -u +%Y-%m-%dT%H:%M:%SZ      # write down the time of the first start: a rollback of the database goes back to it
   docker compose up -d --force-recreate
   docker compose ps -a
   ```

   This one command starts `therapy-service` before `orchestrator-service`. If you ever start the services one by one, keep to
   this: `therapy-service` before `orchestrator-service`, or both together, and `memory-service` together with
   `orchestrator-service`. A therapy service of an older release does not take the orchestrator's reports of a risk (one
   warning, `therapy_risk_reports_unknown`), and an older orchestrator asks memory for no summary of the chat before.

   The start applies the migrations. The time from before it is the one value that a rollback after a schema change needs.
   **When you repeat the start, keep the time of the first one**, also with a corrected release: from then on the migration is in the
   database, and a restore to a later time applies it again. Stop the services in order before a repeated start too: some of them
   may run.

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

   Two different revisions: do step 4. It loses every change since the upgrade, new crisis episodes included, and brings back
   what was taken away since then: erased accounts, old passwords and second factors, the old on-call list. The older release must
   have the commands that correct this. When there is no `/opt/solace.old/scripts/restore_list.py`, do not go back to it: correct
   the new release instead, with a further migration ([Upgrade](#upgrade)).
2. Two different revisions: write down what changed since the first start of the new release, while the database still runs and
   nobody can add to it. [Choose the point](backup-restore.md#choose-the-point) explains the file and how to check it.

   ```bash
   cd /opt/solace
   export SOLACE_IMAGE_TAG=<NEW_TAG>
   docker compose stop caddy
   ( umask 077; set -C; docker compose run --rm --no-deps -T user-service python -m scripts.restore_list --since <TIME_BEFORE_THE_START> > /etc/solace/restore-list.json ) \
     || [ -s /etc/solace/restore-list.json ] || rm -f /etc/solace/restore-list.json
   ```

   In both cases take a backup of the state you are leaving:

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
   Then go through [Before the services start again](backup-restore.md#before-the-services-start-again), from the first point to the
   last: database passwords, old crisis events, revoked tokens, old passwords and second factors, the on-call list, erased
   accounts. It starts the older release in the order that this needs, Caddy last, so skip step 5. If the restore refuses, the same page
   explains its message.
5. **Without a restore:** start the older release:

   ```bash
   cd /opt/solace
   export SOLACE_IMAGE_TAG=<PREVIOUS_TAG>
   docker compose config | head -1      # name: solace
   docker compose up -d --force-recreate
   docker compose ps -a
   docker compose run --rm backup status
   ```

### When the new release keeps Postgres from starting

Step 1 cannot be answered then. Do step 3 first: it stops the stack and puts the release before back into `/opt/solace`. Then
start only its database, ask it, and take the backup and the list of step 2 now, before step 4 or 5:

```bash
cd /opt/solace
export SOLACE_IMAGE_TAG=<PREVIOUS_TAG>
docker compose up -d --wait postgres
docker compose exec -T postgres psql -U postgres -d solace -tAc "SELECT version_num FROM alembic_version"
grep "^SCHEMA_HEAD" /opt/solace/src/solace_infrastructure/database/schema_check.py
docker compose run --rm backup backup-now
( umask 077; set -C; docker compose run --rm --no-deps -T user-service python -m scripts.restore_list --since <TIME_BEFORE_THE_START> > /etc/solace/restore-list.json ) \
  || [ -s /etc/solace/restore-list.json ] || rm -f /etc/solace/restore-list.json
# only when that command does not run: at least the accounts that were erased, for --user-id of scripts.erase_accounts
docker compose exec -T postgres psql -U postgres -d solace -c "SELECT user_id, requested_at FROM erasure_requests ORDER BY requested_at DESC LIMIT 200"
```

The same revision in both: go on with step 5. Two different revisions: go on with step 4. If Postgres does not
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
