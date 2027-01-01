# Deploy runbook

The order of work on a strict host (staging or production): bring-up, upgrade, rollback, teardown and the release gate.
The commands of the AWS host are in [DEPLOY.md](../../infrastructure/aws-staging/DEPLOY.md), and the settings and health
checks of any strict host in [STAGING-BRINGUP.md](../STAGING-BRINGUP.md). None of this has run on AWS yet. What has to be
true before real users is the [readiness review](../release/PRR.md).

The start command in section 3 of [STAGING-BRINGUP.md](../STAGING-BRINGUP.md) and the one at the top of `docker-compose.prod.yml`
are for a stack that does not run. For one that runs, after a render too, first
[stop the services in order](#stop-the-services-in-order): the command alone can lose a crisis.

Open a shell on the AWS host through Session Manager (no SSH). The workstation needs the AWS CLI and the Session Manager plugin
(DEPLOY.md section 4). On Windows use PowerShell, not Git Bash, and let the tool find the host:
`.venv\Scripts\python.exe -m deploy.aws session`. By hand, with the id of the instance and the name of the profile put in:

```bash
aws ssm start-session --target "$INSTANCE" --profile "$PROFILE" --region us-east-1
```

Every `docker compose` command below runs as root in `/opt/solace`, with these two set. **On a production host write `production.env` in place of
`staging.env`**, here and in every block of this page: that host has no other settings file. When compose answers `couldn't find env file`, the
name is the wrong one, and that command did nothing. The other commands of the block may have run: read what they said before you repeat the block with
the right name.

```bash
export COMPOSE_ENV_FILES=/etc/solace/staging.env
export COMPOSE_FILE=docker-compose.yml:docker-compose.prod.yml:docker-compose.observability.yml:docker-compose.backup.yml
```

**Start every block with its `cd /opt/solace`, also when the prompt already says so.** An upgrade and a rollback rename that
directory. A shell that was in it stays in the renamed one (`/opt/solace.old`), and compose there builds the old code and starts
a second, empty project next to the live one.

## Bring-up

1. The stack of the host: DEPLOY.md sections 0 to 4. Its first section has the whole order, with what each step needs.
2. Ship the code, write the settings file, put the age key in place and render the secrets: DEPLOY.md sections 5 and 6.
3. Start. The `migrate` job applies the migrations; every service must become `healthy`. Look for `crisis_lexicon_loaded` with `compiled=used` in
   the logs of orchestrator, safety, therapy, diagnosis and memory. `crisis_lexicon_loaded_in_full` means a slow start and names the reason.
4. Send the test alert ([alerting](alerting.md)), provision the clinicians
   ([clinician onboarding](clinician-onboarding.md)) and do one restore drill ([backup and restore](backup-restore.md)).
5. Admit the addresses of the pilot with `scripts.admissions` ([clinician onboarding, step 5](clinician-onboarding.md#5-admit-the-people-of-the-pilot)).
   Until then nobody can register: everybody gets the usual answer, but no account and no mail. The same at the first upgrade to a
   release with `REGISTRATION_ADMISSION=list`: after the migration, and before people are told to register.

### Prove that the watcher works

Once on every AWS host, before real users come (DEPLOY.md, step 12). The three alarms must say `OK` and their mails must be on. On the host, as root
(**on a production host with `production.env` in place of `staging.env`**):

```bash
cd /opt/solace
export COMPOSE_ENV_FILES=/etc/solace/staging.env
export COMPOSE_FILE=docker-compose.yml:docker-compose.prod.yml:docker-compose.observability.yml:docker-compose.backup.yml
docker compose stop alertmanager
```

**From now on no technical alert reaches anybody**; the crisis pages go their own way. Wait for the mail about `solace-staging-watch-alert-path`, which takes
about 15 to 25 minutes. One about `solace-staging-watch-mail-relay` can come with it, because the check of the mails asks Alertmanager too. Then start it
again, **also when no mail came** in 30 minutes, and also when you have to go in between
(on a production host again with `production.env` in place of `staging.env`):

```bash
cd /opt/solace
export COMPOSE_ENV_FILES=/etc/solace/staging.env
export COMPOSE_FILE=docker-compose.yml:docker-compose.prod.yml:docker-compose.observability.yml:docker-compose.backup.yml
docker compose start alertmanager
docker compose ps alertmanager
```

After a minute the last line must say `healthy`. Look with `status` of the tool until all three alarms say `OK` again, about 15 minutes: until then the watcher
has nothing new to mail. When no mail came, look whether the mail of the watcher is confirmed and switched on (DEPLOY.md sections 3 and 3.1), and repeat the proof.

## Stop the services in order

Do this **before every `up -d --force-recreate` of a stack that runs**: an upgrade, a changed secret or a changed setting. That
command alone stops Postgres, Kafka, Loki and Alloy first, while the services still take messages. A crisis that a
service finds in those seconds cannot be stored. The service holds it in memory only, loses it when it stops, and its last log
line goes with the container: nobody is paged, and nothing shows that a person was missed.

From the first stop until every service is healthy again, nobody can write and nobody is paged. Tell the on-call clinical lead
first, and choose a quiet hour. On the AWS host, silence the watcher too (DEPLOY.md section 3.1), or its alarms go off during a longer
stop, and switch it on again afterwards. `python -m deploy.aws status` names alarms whose mails are still off.

1. Set the two exports from the top of this page, in the shell that you go on with: without them compose does not know autoheal, Loki
   and Alloy. The database, the broker and the log pipeline must work, because the services store and report what they still hold:

   ```bash
   cd /opt/solace
   for S in postgres kafka loki alloy; do ID=$(docker compose ps -a -q "$S") && [ -z "$ID" ] && echo "$S no container" || echo "$S $(docker inspect --format '{{.State.Status}} {{if .State.Health}}{{.State.Health.Status}}{{end}}' $ID)"; done
   ```

   Postgres and Kafka must be `running healthy`, Loki and Alloy `running`. Do not use `docker compose ps` for this: after a full disk it
   can call a dead database healthy ([alerting](alerting.md#does-it-really-run)). `exited healthy` is dead, and
   `no container` was never created ([After a full disk](alerting.md#after-a-full-disk), step 2). With anything else go no further: repair that first
   ([alerting](alerting.md#crisiseventpublishfailures), step 5). **Unless the repair needs this stop** (a rollback, a restore, a
   corrected release, secret or setting): then leave out this step, do steps 2 and 3 all the same, and then
   [step 6 of CrisisEventPublishFailures](alerting.md#crisiseventpublishfailures), because a service that cannot store or send holds
   its crises in memory only.
2. Stop, and look at what the services said while they stopped. First autoheal, which could start a service again, then Caddy, so
   that nobody can write any more, then the nine services. orchestrator-service can need up to 185 seconds, and the others a
   minute: do not cut the stop short. notification-service comes after the seven that may still send a
   crisis, so that it can page for their last ones, and user-service last, because it knows whom to page. Everything else goes on
   running. Put your own work login in the first line: the audit trail names it when a person is shown:

   ```bash
   LOGIN="<your login>"
   cd /opt/solace
   STOPPED_FROM=$(date -u +%Y-%m-%dT%H:%M:%SZ)
   docker compose stop autoheal
   docker compose stop caddy
   docker compose stop orchestrator-service therapy-service diagnosis-service safety-service memory-service personality-service analytics-service
   for TRY in 1 2 3 4 5 6; do      # notification-service takes the last crisis events of the others
     sleep 5
     WAITING=$(docker compose exec -T notification-service /app/docker/entrypoint.sh python -m src.crisis_lookup unsent-events --operator "$LOGIN" 2>&1) || WAITING="the list could not be read: $WAITING"
     case "$WAITING" in *"(0 rows)"*) TRY=done; break ;; esac
   done
   [ "$TRY" = done ] || { echo "CRISIS EVENTS STILL WAIT, or nobody can tell:"; printf '%s\n' "$WAITING"; }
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
   - `CRISIS EVENTS STILL WAIT`: half a minute was not enough for these events, so nobody is paged for them before the services run
     again. Give every `user_id` in the list to the on-call clinical lead by phone now, and write the time into the incident record.
     When the list could not be read, read it as for
     [a time without a notification container](crisis-escalation.md#when-no-notification-container-runs), and phone all the same.
   - `no line about a loss`, and the nine services are `Exited` with another number than `(137)`: go on with the start.
   - `safety_crisis_record_lost`, `safety_crisis_record_retry_full`, or a line that ends in `_crisis_publish_retry_abandoned` or
     `_crisis_publish_retry_full`: **a person may be in danger,
     and nobody was told.** The `user_id` is in the line. Give it to the on-call clinical lead by phone now, with the time, and
     write both into the incident record. Never put an id into a mail or a ticket. The clinical lead decides who takes over
     ([From a user id to help](alerting.md#from-a-user-id-to-help)).
   - `chat_refused_messages_left_at_stop`: the line names nobody. The query of
     [RefusedMessagesLeftAtStop](alerting.md#refusedmessagesleftatstop) does, and Postgres still runs. Then phone as above.
   - `safety_assessment_publish_retry_abandoned` or `safety_assessment_publish_retry_full`: no page is lost. The level was ELEVATED,
     so the person had the resources, but the monitoring summary for the clinicians leaves them out. Give the `user_id` and the time
     to the clinical lead by phone today, and go on.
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
   docker compose run --rm --quiet-build backup backup-now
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
   export SOLACE_IMAGE_TAG=<NEW_TAG>
   date -u +%Y-%m-%dT%H:%M:%SZ      # write down the time of the first start: a rollback of the database goes back to it
   docker compose up -d --force-recreate --no-build
   docker compose ps -a
   ```

   `--no-build`: it is built, so the start asks no registry. This one command starts `therapy-service` before `orchestrator-service`. If you ever start the services one by one, keep to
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

4. When every service is `healthy` and you do not go back any more, remove the images of all releases but this one and the one before.
   Nothing else removes them, and they are on the disk of the database:

   ```bash
   cd /opt/solace
   ( NEW="<NEW_TAG>"; BEFORE="<PREVIOUS_TAG>"; : "${NEW:?}" "${BEFORE:?}"
     docker image ls --format '{{.Repository}}:{{.Tag}}' 'solace/*' \
       | grep -v -e '^solace/sops-tools:' -e ":$NEW\$" -e ":$BEFORE\$" -e '<none>' \
       | while read -r IMAGE; do docker rmi "$IMAGE" </dev/null; done
     docker image prune -f )
   ```

   `<PREVIOUS_TAG>` is the one that you wrote down in step 1: a rollback needs its images. The disk was full, or an alarm came? Then
   do this at once, also before an upgrade: the tag that runs now is then the new one.

Set the same `SOLACE_IMAGE_TAG` in every later shell, also after a reboot: without it compose takes the tag `dev`. A start with
`--no-build` then runs whatever was once built under that name, often the first release, and nothing says so. `docker compose images`
shows the tag, also of containers that have stopped.

## Rollback

Tell the on-call clinical lead first: while the stack is down, nobody is paged for a crisis.

**Never go back to a release from before WS-12.13**: correct the new one instead ([Upgrade](#upgrade)). The older one asks for three
secrets that the render no longer writes ([Rotate a secret](secrets.md#rotate-a-secret)), so user-service would not start, and after a
schema change its restore refuses the backup. It is such a release when `grep -c FERNET_TOKEN_KEY /opt/solace.old/docker-compose.yml`
says anything but `0`. None of them ever ran on a strict host, so this can only happen to somebody who brings up an old one first.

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
2. In both cases [stop the services in order](#stop-the-services-in-order) now, and **read what they said, before anything else**: step 3
   removes the containers with their logs. The release that you take back is the one whose services most likely hold a crisis that
   they could not store, and their last line is all that names the person. Postgres goes on running. **Is it the new release that keeps
   Kafka, Loki or Alloy from running?** Then leave out step 1 of that section, do its steps 2 and 3 all the same, and then
   [step 6 of CrisisEventPublishFailures](alerting.md#crisiseventpublishfailures).

   Two different revisions: write down what changed since the first start of the new release. Do it after that stop, so that the
   list has what the services stored at the end. [Choose the point](backup-restore.md#choose-the-point) explains the file.
   **Go on only when the first command said `written: ...` and the last line ends with `was written at` and a time of just now**, since
   `<TIME_BEFORE_THE_START>`; it may name differences. With any other answer there is no list of today, and after step 4 nothing can
   write one. `cannot overwrite existing file`: a list is there already. Move one of an older, closed incident away and repeat the
   block; with one of this incident go on with [the second restore](backup-restore.md#a-second-restore-in-the-same-incident).

   ```bash
   cd /opt/solace
   export SOLACE_IMAGE_TAG=<NEW_TAG>
   docker compose stop caddy
   ( umask 077; set -C; docker compose run --rm --quiet-build --no-deps -T user-service python -m scripts.restore_list --since <TIME_BEFORE_THE_START> > /etc/solace/restore-list.json ) \
     && docker compose run --rm --quiet-build --no-deps -T user-service python -m scripts.restore_list --compare - < /etc/solace/restore-list.json \
     || [ -s /etc/solace/restore-list.json ] || rm -f /etc/solace/restore-list.json
   ```

   In both cases take a backup of the state you are leaving:

   ```bash
   cd /opt/solace
   export SOLACE_IMAGE_TAG=<NEW_TAG>
   docker compose run --rm --quiet-build backup backup-now
   ```

3. Stop, and put the release before back. Never remove the volumes: they hold the database.

   ```bash
   cd /opt/solace
   docker compose down \
     && test -d /opt/solace.old && rm -rf /opt/solace.failed \
     && mv /opt/solace /opt/solace.failed && mv /opt/solace.old /opt/solace \
     && cp -a /opt/solace.failed/deploy/secrets/. /opt/solace/deploy/secrets/ \
     && echo "the release before is back"
   ```

   **Go on only when the last line says `the release before is back`.** When `docker compose down` fails and `/opt/solace.old` is still there, no directory was
   moved: `/opt/solace` is still the new release. Correct what it names, then repeat the block. When the line is missing all the same, for example
   because the window closed, look with `ls -d /opt/solace*` before you type anything else. When `/opt/solace.old` is gone and `/opt/solace.failed` is
   there, an earlier run has already put the release before back: run `cp -a /opt/solace.failed/deploy/secrets/. /opt/solace/deploy/secrets/` and go on.

   The `cp` keeps the newer encrypted secrets. **Never render the older file**, also not after a later reboot: it brings back
   values that you may have revoked, and passwords that the database no longer has. The rendered secrets in `/run/secrets` are
   still those of the newer file, so nothing has to be rendered now.
4. **Only after a schema change:** restore the database to the time before the first start of the new release, which you wrote
   down in the upgrade. The time of a repeated start is too late.

   ```bash
   cd /opt/solace
   export SOLACE_IMAGE_TAG=<PREVIOUS_TAG>
   docker compose stop
   docker compose run --rm --quiet-build pg-restore --wipe --target-time <TIME_BEFORE_THE_START>
   ```

   Without `--target-time` the restore goes on to the last change, also with `--backup-id`, and so applies the migration again.
   Then go through [Before the services start again](backup-restore.md#before-the-services-start-again), from the first point to the
   last: database passwords, old crisis events, revoked tokens, old passwords and second factors, the on-call list, erased
   accounts. It starts the older release in the order that this needs, Caddy last, so skip step 5. If the restore refuses, the same page
   explains its message.
5. **Without a restore:** start the older release. Its images are still on the host; only when compose says `No such image`, leave
   `--no-build` out:

   ```bash
   cd /opt/solace
   export SOLACE_IMAGE_TAG=<PREVIOUS_TAG>
   docker compose config | head -1      # name: solace
   docker compose up -d --force-recreate --no-build
   docker compose ps -a
   docker compose run --rm --quiet-build backup status
   ```

### When the new release keeps Postgres from starting

Step 1 cannot be answered then, and the services cannot store what they still hold: a crisis that is only in their memory is lost
when they stop. So do steps 2 and 3 of [Stop the services in order](#stop-the-services-in-order) all the same, without its step 1, and
phone the clinical lead about every line of loss. A service that was killed or wrote none proves nothing: do
[step 6 of CrisisEventPublishFailures](alerting.md#crisiseventpublishfailures) too.

Then do step 3 first: it stops the stack and puts the release before back into `/opt/solace`. Then
start only its database, ask it, and take the backup and the list of step 2 now, before step 4 or 5:

```bash
cd /opt/solace
export SOLACE_IMAGE_TAG=<PREVIOUS_TAG>
docker compose up -d --wait postgres
docker compose exec -T postgres psql -U postgres -d solace -tAc "SELECT version_num FROM alembic_version"
grep "^SCHEMA_HEAD" /opt/solace/src/solace_infrastructure/database/schema_check.py
docker compose run --rm --quiet-build backup backup-now
( umask 077; set -C; docker compose run --rm --quiet-build --no-deps -T user-service python -m scripts.restore_list --since <TIME_BEFORE_THE_START> > /etc/solace/restore-list.json ) \
  && docker compose run --rm --quiet-build --no-deps -T user-service python -m scripts.restore_list --compare - < /etc/solace/restore-list.json \
  || [ -s /etc/solace/restore-list.json ] || rm -f /etc/solace/restore-list.json
# only when that command does not run: at least the accounts that were erased, for --user-id of scripts.erase_accounts
docker compose exec -T postgres psql -U postgres -d solace -c "SELECT user_id, requested_at FROM erasure_requests ORDER BY requested_at DESC LIMIT 200"
```

For step 4 you need the list. **Go on only when its command said `written: ...` and the read-back behind it ends with
`was written at` and a time of just now**, as in step 2. `cannot overwrite existing file`: move a list of an older, closed incident away
and repeat that command.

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
`MedCodex-Local`, together with the host policy and the role policy, and has created the permissions boundary (DEPLOY.md section
0.1), and the stack of DEPLOY.md section 2 exists. The gate needs no secret. If the policy is still not attached when the gate
is due, the gate stops for the owner. It never falls back to local Docker or to another host.

**The gate starts a whole strict stack of its own on that host, so it runs before the product is started, and never beside a stack with users.** The
host has memory for one. The gate stops at once when the stack runs, when another gate runs, or when less than 12 GB of memory is free. On a host
that has run the stack, first switch the mails of the watcher off (DEPLOY.md section 3.1), do [Stop the services in order](#stop-the-services-in-order),
read what they said, and then stop the rest with the first block of DEPLOY.md section 8. For a host with users that means that nobody can write and nobody is paged for
up to a day, so take a second host for the gate instead.

From the operator's workstation, which must not sleep until it ends (up to 24 hours; `-TimeoutHours` allows up to 48):

```powershell
.\scripts\test\release_gate.ps1 -Rev <commit id> -Environment production
```

When PowerShell answers that running scripts is disabled, type `Set-ExecutionPolicy -Scope Process Bypass` first, in the same window.

It runs a read-only preflight first (exit 3 is the stop). Record the commit id and the two run results in the
[readiness review](../release/PRR.md), and only those of a run that ended with `GATE PASSED`. `-Rehearsal` runs on local
Docker and never counts. When the host stops the gate, or the gate breaks off before its tests have a result, a line that begins with `the host says:` names
the reason. Without such a line, look for a red test in the results.

### When a gate was cut off

At its end the gate removes its stack, its images and its files from the host, also when it fails or its time is over. It cannot do that when the host started again
in the middle or somebody cancelled the command in the AWS console. And when the workstation slept or lost its network, the gate may still run, although
the window says `GATE FAILED`. While one runs, no other gate starts, and `first-start` does not start the product. The next gate removes what an
earlier one left. When an image cannot be removed, it goes on all the same; when a container cannot, it stops and names it.

**Remove what is left before you start the product**, also when no gate runs any more: after a reboot the containers of the gate come back by themselves, and the
host has no memory for them and the product. `first-start` stops and names them. To look, on the host, as root (`first-start` holds the same lock while it works):

```bash
flock -n /run/solace-release-gate.lock true && echo "no gate runs" || echo "a gate still runs"
docker ps --format '{{.ID}}|{{.Label "com.docker.compose.project"}}|{{.Image}}|{{.Names}}' | awk -F'|' '$2 != "solace" && $2 != "solace-drill" && ($2 ~ /^solace-/ || $3 ~ /^solace\/[^:]*:gate-/ || $4 ~ /^solace-e2e-/) {print $4}'
```

Every line after the first is a container of a gate.

A gate that still runs and that nobody waits for is ended with the next command. It then uploads what it has and cleans up by itself, which takes some
minutes. Look again with the first one:

```bash
pkill -f 'scripts/(test/release_gate|ci/build_images)\.py'; flock -n /run/solace-release-gate.lock true && echo "no gate runs" || echo "a gate still runs"
```

Only when no gate runs, and you do not start another one now, remove what is left. These commands never touch the stack of the product (the
compose project `solace`), its volumes, or a restore drill (`solace-drill`). A gate also leaves stacks of its tests, such as `solace-deploytest-` with a number,
and those hold its images, so the containers go first:

```bash
docker ps -aq --filter name=solace-e2e- | xargs -r docker rm -f -v >/dev/null
docker ps -a --format '{{.ID}}|{{.Label "com.docker.compose.project"}}|{{.Image}}|{{.Names}}' | awk -F'|' '$2 != "solace" && $2 != "solace-drill" && ($2 ~ /^solace-/ || $3 ~ /^solace\/[^:]*:gate-/ || $4 ~ /^solace-e2e-/) {print $1}' | xargs -r docker rm -f -v >/dev/null
docker volume ls --filter label=com.docker.compose.project --format '{{.Name}}|{{.Label "com.docker.compose.project"}}' | awk -F'|' '$2 ~ /^solace-/ && $2 != "solace-drill" {print $1}' | xargs -r docker volume rm >/dev/null
docker network ls --filter label=com.docker.compose.project --format '{{.Name}}|{{.Label "com.docker.compose.project"}}' | awk -F'|' '$2 ~ /^solace-/ && $2 != "solace-drill" {print $1}' | xargs -r docker network rm >/dev/null
docker images --filter reference='solace/*:gate-*' --format '{{.Repository}}:{{.Tag}}' | xargs -r docker rmi >/dev/null
rm -rf /opt/solace-release /tmp/????????????????????????????????????????.zip
```
