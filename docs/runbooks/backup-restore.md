# Runbook: backup and restore

How Postgres is backed up, how to restore it, and the monthly drill (MVP-037, D-09). Postgres holds every record that
must survive: accounts, consents, chats, crisis episodes and the audit trail.

**Not backed up:** Redis (sessions, revoked tokens, rate limits), Kafka (events in transit; the outbox is in Postgres) and
Weaviate (search copies of rows that are in Postgres). [Before the services start again](#before-the-services-start-again)
says what that means after a restore.

## What runs

`docker-compose.backup.yml` adds the service `pg-backup`. **Without that file nothing is backed up.**

| What | How often | Where |
|---|---|---|
| WAL (every change of the database) | A WAL file ends after 5 minutes with a change, or when it is full. The agent ships it within 30 s. | `wal/<file>.gpg` |
| Base backup (a full physical copy) | Every 24 hours, and whenever the last one no longer fits: after a stop of the agent, after a restore, after any new key | `base/<id>/` |

- Every file is encrypted with `BACKUP_ENCRYPTION_KEY` (gpg, AES256) before it reaches the target. **Without that key no
  backup can be read.** Keep it off the host, with the SOPS file ([secrets runbook](secrets.md)), and in escrow
  ([Escrow](secrets.md#escrow)), like every other key that the rows need.
- `manifest.json` of a base backup names those keys by ids (`key_ids`, `encryption_key_id`), never the keys. A restore compares
  them with the keys of the host and refuses when one is missing ([below](#when-the-keys-do-not-fit)).
- The target is the host directory `BACKUP_TARGET_DIR`. It must exist; compose never creates it. Use a directory inside an
  encrypted external volume, not the mount point itself: when the volume is not mounted, the directory is missing and the
  containers do not start, instead of filling the root disk.
- With `BACKUP_S3_URI` and `BACKUP_KMS_KEY_ID` in the settings file, everything is also copied to that bucket (SSE-KMS, with the
  host's instance role). Without it the only copy is on this host. The copy to a real bucket is not proved yet (WS-03.11).
- Base backups are removed after 35 days (`BACKUP_RETENTION_DAYS`), with the WAL that only they needed. The newest one is
  never removed. Expired ones go also while new ones or the upload fail. An erased account therefore stays in the encrypted backups for at most 35 days (D-24).

**Targets (D-09):** at most 15 minutes of changes are lost (RPO), and the service is back within 4 hours (RTO).

Two alerts watch the age of the last success: `BackupStale` (base backup older than 26 hours) and `WalArchiveStale` (WAL
older than 20 minutes). A WAL stamp means that Postgres answered, archived without an error, and that everything it had
archived was on the target, and in the bucket when there is one. So a quiet database does not raise it.

## Commands

As root, in the repository root (`/opt/solace` on the AWS host), once in each shell:

```bash
export COMPOSE_ENV_FILES=/etc/solace/staging.env
export COMPOSE_FILE=docker-compose.yml:docker-compose.prod.yml:docker-compose.observability.yml:docker-compose.backup.yml
export SOLACE_IMAGE_TAG=<PRESENT_TAG>     # the tag of the release that runs; "docker compose images" shows it
```

The commands of this runbook build their image from the present directory first. So they always run the scripts of the release in
it, also in a shell without the tag.

```bash
docker compose run --rm backup status
docker compose run --rm backup backup-now
docker compose run --rm backup restore-latest
docker compose run --rm pg-restore --target-time 2026-12-25T09:30:00Z --wipe
```

- `status` prints the two last successes, the newest backup and `backup_target=local` or `s3`. It fails when one is too old, when
  there is no backup, and while the newest one does not fit the database: after a restore, or after the archiving was off, until
  the agent has made a new base backup. The reason follows on stderr.
- `backup-now` takes a base backup now, for example before a release. It waits for a running one.
- `restore-latest` restores the newest base backup and all WAL after it, into an empty data volume.
- `pg-restore` does the same with choices: `--target-time` (UTC) stops just before a mistake, `--backup-id` starts from an
  older base backup (the names in `base/`), and `--wipe` replaces a database that is still there. `--accept-loss` and
  `--accept-key-mismatch` are for the cases in which it refuses; the message names them. `--timeline` is too. With a
  `--target-time` the restore refuses a timeline that does not hold that time, and names the one that does. **Without a
  `--target-time` nothing is refused:** then you have to know which one you want. You need the option for a time later than that of an
  earlier restore, but before the moment when you made it. For a time after you made it, leave the option out
  ([which timeline](#a-second-restore-in-the-same-incident)).
- `backup age-metric <seconds>` is for drills of the two alerts. It only makes the stamps older. First run
  `docker compose stop pg-backup`, because the running agent stamps again within 30 s.

| Exit code | Meaning |
|---|---|
| `0` | Done. `status`: both are fresh, and the newest base backup fits the database. |
| `1` | Refused or failed; the message says why. `status`: not backed up, or not freshly. |
| `2` | Restore only: postgres is running. Stop it first. |
| `3` | Restore only: the keys of this host do not fit the backup, or that cannot be told. Nothing was changed. |
| `64` | A wrong command or argument. |

A restore prints `restore_seconds=<n> backup_id=<id> recovered_to=<time>`. The last one is the time of the newest change that
is in the restored database.

## Restore

Tell the on-call clinical lead first: while the stack is down, nobody is paged for a crisis.

### Choose the point

- **The volume or the host is lost:** restore everything.
- **Wrong data was written or deleted:** choose a time just before it. Every change after that time is lost, new crisis
  episodes included, and what was taken away since then comes back: erased accounts, old passwords and second factors, consents
  that were withdrawn, the on-call list of that time.

**So write down what changed since then, before you restore.** Stop Caddy first, so that nobody can add to it. The command only
reads, and needs nothing but Postgres:

```bash
cd /opt/solace
docker compose stop caddy
( umask 077; set -C; docker compose run --rm --no-deps -T user-service python -m scripts.restore_list --since <TARGET_TIME> > /etc/solace/restore-list.json ) \
  || [ -s /etc/solace/restore-list.json ] || rm -f /etc/solace/restore-list.json
docker compose run --rm --no-deps -T user-service python -m scripts.restore_list --compare - < /etc/solace/restore-list.json
```

- `<TARGET_TIME>` is the time of the restore, as `2026-12-25T09:30:00Z`. The last line counts what was found. When it says
  `failed`, or names bad arguments, there is no list, and the block has removed the empty file: correct the cause and repeat it.
- The third command reads the file back. It may name differences, but it must not say `the list cannot be read`. A file that is empty
  or that cannot be read, for example after Ctrl-C, is no list: remove it and repeat the block.
- An existing file is never replaced: it can hold what no database knows any more. When there is one of the same incident, go on
  with [the second restore](#a-second-restore-in-the-same-incident). Move one of an older, closed incident away.
- `this database was restored after that time`: nothing was written. When there is a list from before that restore, go on with
  [the second restore](#a-second-restore-in-the-same-incident). When there was none, repeat the block with
  `--since <TARGET_TIME> --first`.
- When the restore then refuses the time and you choose an **earlier** one, the list begins too late. Start Postgres
  (`docker compose up -d --wait postgres`) and write it again for the new time, as for a second restore.
- The file holds ids, times and flags: the erased accounts, the accounts whose password or second factor changed, the decisions
  about consents, the on-call list with the care teams, and the crisis alerts and events. No name, address, text, password or secret is in it, but it says
  who was in a crisis. It stays in `/etc/solace`, for root only, and the last point below says when to delete it.
- The audit trail does not see this reading. Write your name and the time into the incident record.

**When the old database is gone** (the host or the volume is lost), there is nobody to ask before the restore. A restore of
everything brings back all changes up to the last archived one, so erasures, passwords and the on-call list are those of that
moment, `recovered_to`. Nothing older comes back, and no list is needed. What is not in it are the changes of the last moments,
15 minutes at most. Nothing on the host knows them, so ask:

- support, which deletions were confirmed and which passwords were changed after `recovered_to`, and the operators, which second
  factors they reset. Give these ids to the commands below with `--user-id` in the place of `--list -`;
- the clinical lead, who has been on call since then, and which patients were assigned;
- the people on call and whoever reads the fallback mailbox, which pages came after `recovered_to`. An alert that is in a page
  and not in the database is a crisis that only this mail knows of.

To go back to an earlier time after such a loss, restore everything first, do point 1 of the
[checklist](#before-the-services-start-again), write the list from that database with `--first`, and then restore to the earlier time.

#### A second restore in the same incident

The first one went back too far, or not far enough. **Keep the first list, and use it again.** The database is a restored one now: it
does not know who was erased, which password was replaced and who was on call before the first restore. A list of it alone is almost
empty, and every check after it would be green. So have the command join both. Do it with the database that is there, which may
have changes of its own since the first restore. It has to run, with point 1 of the [checklist](#before-the-services-start-again) done:

```bash
cd /opt/solace
docker compose stop caddy
( umask 077; docker compose run --rm --no-deps -T user-service python -m scripts.restore_list --since <TARGET_TIME> --also - < /etc/solace/restore-list.json > /etc/solace/restore-list-new.json ) \
  && mv /etc/solace/restore-list.json "/etc/solace/restore-list-$(date -u +%Y%m%dT%H%M%SZ).json" \
  && mv /etc/solace/restore-list-new.json /etc/solace/restore-list.json
docker compose run --rm --no-deps -T user-service python -m scripts.restore_list --compare - < /etc/solace/restore-list.json
```

`<TARGET_TIME>` is the time of the second restore, earlier or later than the first. When the command fails, the first list stays
where it is: correct the cause and repeat it. Then restore, and go through the whole checklist, from its first point.

**Give the second restore the right timeline.** The old timeline ended when you made the first restore, and a new one began. The new
one never had what the first restore left behind, and the old one has nothing of what was written since. So compare the time
that you want with two others: the time to which the first restore went, and the moment when you made it.

The table is for **one** earlier restore. If you have restored more than once, a wrong one included, each of them began a timeline of
its own: do not use the table, and always give `--timeline <n>`. The number is the `timeline` in the `manifest.json` of the newest base
backup whose `completed_at` is before the time that you want.

| What you want back | The option |
|---|---|
| A time before the one to which the first restore went | Leave it out. When the restore asks for a number, either will do. |
| A time between that one and the moment when you made the first restore, or everything up to that moment | **`--timeline <n>`**, the older number: the one that the first restore of this incident printed, `restoring ..., timeline <n>`. |
| A time after you made the first restore, or everything up to now | **Leave it out.** When the restore asks for a number, take the newer one. |

**With a `--target-time` the restore checks it**, before it changes anything. It refuses a timeline that does not hold the time, says
which times each timeline holds, and which one to take:

- The new one does not hold a time from the second row: `timeline <n> does not hold the target time`.
- The old one does not hold a time from the third row: it is `later than the last archived change`. Do not take "none" then: that gives
  the database of the moment before the first restore, with its mistakes, and without everything that was written since.
- `Only --timeline <n> holds the target time`: repeat the command with that number, also after more than one restore.
- `No timeline holds it`: nobody changed anything near that time, or it is later than everything. For the database just before
  the earlier restore take the older number and no `--target-time`; for a later one take one of the times that the message names.

**It cannot check a restore without a `--target-time`**, or a timeline whose WAL or history is no longer there: that **can give a wrong
database without an error**. So look at the last line of the restore: `recovered_to` must be close to the time that you want. If it is
not, restore once more, with the right timeline; nothing on the target is lost by it. That is then more than one restore, so take the
number from the manifest, as above the table.

### Restore on the same host

```bash
docker compose stop
docker compose run --rm pg-restore --wipe
```

Add `--target-time` for a point in time.

The agent stops before Postgres does. It has Postgres finish the open WAL file and ships it. What the services write after that,
while they stop, waits in the volume `solace_pg_wal_spool`; so does all WAL of a time in which the agent was dead or the target full.
A restore replays that too, so **never remove that volume before a restore**. After a crash of Postgres the last changes are only in
the old data directory; `--wipe` takes them out before it deletes it, into the volume `solace_pg_wal_restore`, and so it does with a
WAL file whose copy on the target cannot be read. They stay there, also after a restore that has replayed them: without them no
earlier moment of that time can be restored. The message says so: **do not remove that volume then.** `pg-backup` ships them to
the target once Postgres runs again, and empties it.

When the data volume itself is damaged, remove it and restore into a new one. Do not start postgres in between: it would create
an empty database, which the restore then refuses to overwrite.

```bash
docker compose rm -sf postgres pg-backup
docker volume rm solace_postgres_data
docker compose run --rm pg-restore
```

A restore that ends with `Nothing was changed` has not touched the old database. All WAL is put together and checked before that
point: a hole in it, a file that cannot be read, and a target time that no change follows are found there. After any other
failure the data directory is incomplete and Postgres refuses to start on it; correct the cause and restore again with `--wipe`.

**`--accept-loss`** restores what comes before a hole or an unreadable file, and drops the rest. The message says up to
which change. Look first whether the missing file is in the bucket or on another copy of the target.

**Disk space:** all WAL since the base backup is unpacked while the old database is still there (16 MB a file). When the disk is
full, the restore says `cannot write ... to the volume pg_wal_restore` and has changed nothing. Free some space, or start from a
newer base backup, which needs less WAL. Do not delete the old data volume for it: it may hold the last changes.

**`--timeline <n>`** follows an older timeline. Every restore starts a new one, and by default the next restore follows the
newest, which has nothing of what the earlier restore left behind. Take the older number when that one went back too far: for a later
time that is before the moment when it was made, and for any change that it left behind. With a `--target-time` the message names the
number; without one no message asks for it once `pg-backup` has run after the earlier restore. For a time after it was made, leave the
option out: the older timeline ended there. For a time before that of the earlier restore either number will do. **First join the
lists** ([above](#a-second-restore-in-the-same-incident)). Add the other `--target-time`, or none for everything up to the moment of the earlier restore.
The restore refuses when WAL is missing that the earlier one still had.

### When the keys do not fit

`key material does not match backup manifest: <names>` and exit code 3 mean that rows of the backup need keys that this host does
not have. They would come back as unreadable text, so nothing is restored.

- **A new host with new keys:** render the secrets of the lost environment, from its SOPS file or from escrow
  ([Escrow](secrets.md#escrow)). Never make new ones for a host that takes over data.
- **A backup from before a rotation of the master or the audit key:** the old key belongs into `ENCRYPTION_RETIRED_KEYS_JSON` or
  `AUDIT_HMAC_RETIRED_KEYS_JSON`, as the rotation of the secrets runbook puts it. Then the restore accepts it.
- **`ENCRYPTION_KEY_ID`:** the key is right, but the settings file gives it another id. Set the id of the message's backup:
  `encryption_key_id` in its `manifest.json`.
- **`BACKUP_ENCRYPTION_KEY`, or a key that has no retired form:** render the SOPS file of the time of the backup, from
  `deploy/secrets/history/`.

A restore that ends before a later base backup with other keys does not stop, because no backup knows when exactly the keys were
replaced. It says `the later base backup ... has other keys: <names>`. When the rotation was before your `--target-time`, stop
there and restore with the new keys, and the old ones among the retired: the last changes need the new ones.

`--accept-key-mismatch` restores in spite of it. It is for an examination of what can still be read, on another project name as in
[the drill](#the-drill-every-month). Never start the services on such a database: they would add rows under other keys, and
the audit trail would no longer verify. A signing key that differs is only reported; no stored data needs it.

### Restore on a new host

1. Follow `infrastructure/aws-staging/DEPLOY.md` up to and including section 6.3, with the secrets of the lost host. The
   render must hold the `BACKUP_ENCRYPTION_KEY` of the time of the backup, and every other key: the rows are encrypted with them.
   When the operator's age key is lost, a custodian renders with theirs ([Escrow](secrets.md#escrow)).
2. Mount the backup volume and set `BACKUP_TARGET_DIR`, or copy the bucket: `aws s3 sync <BACKUP_S3_URI> <BACKUP_TARGET_DIR>`.
3. `docker compose build pg-backup`, then `docker compose run --rm pg-restore`.

### Before the services start again

Go through the points in this order, as root in `/opt/solace`. **Do not start anything else before its point, and Caddy last**:
until then no person can reach the restored accounts. The commands are safe to repeat. Without `--confirm` those that change
something only say what they would do, so look at that first. `ops.jane` stands for your operator name, which goes into the
audit trail.

Every `docker compose` command needs the variables of [Commands](#commands). After a rollback the tag is that of the older
release.

**1. Start only the database, and give it the present passwords.** The restored roles have those of the restored time, and no
command below gets in when one was rotated since. It harms nothing when none was. This is "Database passwords" of the secrets
runbook without its last line, which would start everything.

```bash
cd /opt/solace
docker compose up -d --force-recreate --wait postgres
docker compose exec -T postgres sh -c '
  APP_PASSWORD=$(cat /run/secrets/POSTGRES_PASSWORD) MIGRATOR_PASSWORD=$(cat /run/secrets/POSTGRES_MIGRATOR_PASSWORD) \
  SUPERUSER_PASSWORD=$(cat /run/secrets/POSTGRES_SUPERUSER_PASSWORD) \
  psql -X -q -v ON_ERROR_STOP=1 -v VERBOSITY=terse -U postgres -d solace' <<'SQL'
\getenv app APP_PASSWORD
\getenv migrator MIGRATOR_PASSWORD
\getenv superuser SUPERUSER_PASSWORD
SET log_statement = 'none';
SET log_min_duration_statement = -1;
SET log_min_error_statement = panic;
ALTER ROLE solace_app PASSWORD :'app';
ALTER ROLE solace_migrator PASSWORD :'migrator';
ALTER ROLE postgres PASSWORD :'superuser';
SQL
```

**2. See what is left to do.** The command compares the restored database with the list. It exits 4 while something is left to do
(`todo=yes`), and 0 when nothing is. Its lines with `todo=no` are for a person to know.

```bash
docker compose exec -T postgres psql -U postgres -d solace < scripts/db/crisis_events.sql
docker compose run --rm --no-deps -T user-service python -m scripts.restore_list --compare - --target-time <TARGET_TIME> < /etc/solace/restore-list.json
```

- **Without a list** (a restore of everything), run this in its place, here and in point 8. It needs no file, and names the erasures
  that are not confirmed, and whether nobody is on call:
  `docker compose run --rm --no-deps -T user-service python -m scripts.restore_list --no-list`
- `<TARGET_TIME>` is the `--target-time` of the restore. **Look first that `recovered_to`, in the last line of the restore, is close to
  it.** The command only knows the time that you type. When `recovered_to` is much earlier although people used the app until
  `<TARGET_TIME>`, the restore followed the wrong timeline: do not go on, and restore again. That is more than one restore, so give
  `--timeline` with the number from the manifest ([a second restore](#a-second-restore-in-the-same-incident)).
- `check=list state=begins_too_late`: the list begins after that time, and nothing knows what was changed between the two. Do not go
  on. Restore once more, in either case **with `--timeline <n>`**, the number that the first restore of this incident printed
  (`restoring ..., timeline <n>`), because the time that `since=` names is before that restore:
  - with the time that `since=` names as `--target-time`; or
  - when you need the earlier time: without `--target-time`. Do point 1 on that database, write the list again as for
    [a second restore](#a-second-restore-in-the-same-incident), and then restore to the earlier time.

  Without the number the first way is refused, or gives the same database again when nobody can tell; the second always gives it. This
  line is gone all the same.
- The last line says since when the list is, and when it was written. Look whether that is the list of this incident.
- `check=consent state=granted_again`: this person had withdrawn the consent, and the restore gave it back. No command corrects it.
  With `consent_type=crisis_contact`, a page shows the name and the contact details of this person again: tell the people on
  call before point 8 that they must not use them. For every type, support asks the person to withdraw it again in the app.
  `state=missing` is a consent that was given and is lost: the app asks for it again where it needs it.

**3. Old crisis events.** Go through the three tables and the lines with `check=crisis` together with the clinical lead, who
decides about each one:

- *First table:* these rows of `event_outbox` and `event_dead_letter`, of every service, page clinicians at the start, also for
  crises that may be over. The ones that failed for good page nobody.
- *Second table:* these events were sent to Kafka, and no service dealt with them. Nothing sends them again. **Assume a crisis
  that nobody was told about:** give the user id to the clinician on call by phone.
- *Third table, and `state=open_again`:* these alerts are open, some of them again. Each is sent to the backups and the fallback
  mailbox in the first minute. Tell them before point 8, and let a clinician acknowledge those that are over.
- `state=lost`: the database does not know this crisis any more. The clinical lead makes sure that somebody follows it up.
- `state=closed_again`: when the list was written, this alert was open, and nobody had acknowledged it since the last page. The
  restored one is closed, so **nothing pages it any more.** Give the user id to the clinician on call by phone, now.
- `state=lower_again`, or any line with `has_level=`: the crisis had risen to `level`, and the database knows only `has_level`. Whoever
  follows it up must hear the higher one, also when the alert is open and is paged again.

**4. Revoked tokens.** Redis is not backed up. On a new host it has forgotten every revoked session, so replace the key that
signs the user tokens (`AUTH_PRIVATE_KEY_PEM`). Do it as after a compromise of the user key, never with `new_jwt_key`, which keeps the
old tokens valid: [Rotate a secret](secrets.md#rotate-a-secret), up to and including the render. **Leave out its last step,
`docker compose up -d --force-recreate`**: it would start Caddy and the pager now, with the erased accounts, the old passwords and the
old on-call list. Point 5 starts the services with the new key. Every user then has to log in again.

**5. Start the services, but neither Caddy nor the one that pages.**

```bash
docker compose config --services | grep -vxE 'caddy|notification-service' | xargs docker compose up -d --force-recreate
docker compose ps -a
```

Go on when `user-service` is `healthy`. From now on nobody is paged for a crisis until point 8, so do not stop in between.

**6. Old passwords and second factors.** The restore brought back every password and second factor that was replaced since then,
also one that was replaced because somebody else had it.

```bash
docker compose run --rm --no-deps -T user-service python -m scripts.end_credentials --list - --operator ops.jane < /etc/solace/restore-list.json
docker compose run --rm --no-deps -T user-service python -m scripts.end_credentials --list - --operator ops.jane --confirm < /etc/solace/restore-list.json
```

These accounts then open only with a new link of "Forgot password". The command also removes their links to Google accounts, one that
somebody else made included; `google_links` says how many there were. Whoever signs in with Google has to link the account again with
the new password. It must end with exit code 0 before Caddy starts. That no
mail can go out yet is no reason to leave one out. An account that the restored database does not know shows `no_account`: it is
done.

**7. The on-call list and the care teams.** The restored ones are of the restored time: a page could go to somebody who is off
duty, and their mailbox would accept it. `check=roster` and `check=care_team` say what differs. Correct it with the routes of
the [onboarding runbook](clinician-onboarding.md#3-on-call-backup-and-patients), from inside, because Caddy is still down. Sign
in as an ADMIN; paste the answers when you are asked:

```bash
api() { docker compose exec -T user-service curl -sS -H 'Content-Type: application/json' "$@"; echo; }
as_admin() { printf 'header = "Authorization: Bearer %s"\n' "$TOKEN" | api -K - "$@"; }
V1=http://127.0.0.1:8001/api/v1
read -rsp '{"email": "...", "password": "..."}: ' LOGIN; echo
printf '%s' "$LOGIN" | api -d @- "$V1/auth/login"
read -rsp '{"mfa_token": "...", "code": "<code of the app>"}: ' FACTOR; echo
printf '%s' "$FACTOR" | api -d @- "$V1/auth/mfa/verify"
read -rsp 'access_token, without the quotes: ' TOKEN; echo
```

```bash
as_admin -X PUT -d '{"on_call": true, "backup": false}' "$V1/admin/clinicians/<USER_ID>/on-call"      # wants=primary
as_admin -X PUT -d '{"on_call": true, "backup": true}' "$V1/admin/clinicians/<USER_ID>/on-call"       # wants=backup
as_admin -X PUT -d '{"on_call": false, "backup": false}' "$V1/admin/clinicians/<USER_ID>/on-call"     # wants=off
as_admin -d '{"clinician_id": "<CLINICIAN_ID>", "user_id": "<USER_ID>"}' "$V1/admin/assignments"      # state=missing
as_admin "$V1/users/on-call-clinicians"
```

- Put the right people on call before you take anyone off. Then read the list: the right people, at least two, with the right
  addresses. An address that was changed since the restored time is the old one again.
- `state=account_missing`: this clinician was provisioned after the restored time and needs a new account
  ([onboarding](clinician-onboarding.md#1-create-the-account)), and then the same duty and patients. Until then put somebody
  else on call.
- An ADMIN of point 6 cannot sign in: no mail goes out yet. Use another one, or create one with `--role ADMIN`
  ([onboarding](clinician-onboarding.md#1-create-the-account)). It gets in with the second block below.
- `state=no_primary_on_call`: nobody would be paged first. Put somebody on call as a primary.
- `state=active_again` is an account that had been suspended. No command suspends one: give it to the engineering team, and do
  not start Caddy before it is done. `state=not_in_the_list` needs a look, and no command removes an assignment either.

For a new ADMIN, after the first three lines of the block above, which define `api`, `as_admin` and `V1`. The password is set with the
token of the link, and the answer of the login has an `enrollment_token`. The answer of `enroll/start` has the `secret` for the
authenticator app, and the last one has ten recovery codes and the `access_token` for the block with the changes. Keep the codes as
[the onboarding](clinician-onboarding.md#4-second-factor) says, and clear the terminal.

```bash
read -rsp '{"token": "<of the link>", "new_password": "..."}: ' SETUP; echo
printf '%s' "$SETUP" | api -d @- "$V1/users/account-setup"
read -rsp '{"email": "...", "password": "<the new one>"}: ' LOGIN; echo
printf '%s' "$LOGIN" | api -d @- "$V1/auth/login"
read -rsp 'enrollment_token, without the quotes: ' TOKEN; echo
as_admin -X POST "$V1/auth/mfa/enroll/start"
read -rsp 'the first code of the app: ' CODE; echo
printf 'header = "Authorization: Bearer %s"\ndata = "{\\"code\\": \\"%s\\"}"\n' "$TOKEN" "$CODE" | api -K - "$V1/auth/mfa/enroll/confirm"
read -rsp 'access_token, without the quotes: ' TOKEN; echo
```

**8. Erased accounts.** Accounts that were erased after the restored time are back, with everything that they had. Erase each
one again. The other services do their part when they get the event, and that includes the one that pages. So start it now:

```bash
docker compose run --rm --no-deps -T user-service python -m scripts.erase_accounts --list - --operator ops.jane < /etc/solace/restore-list.json
docker compose run --rm --no-deps -T user-service python -m scripts.erase_accounts --list - --operator ops.jane --confirm < /etc/solace/restore-list.json
docker compose up -d --force-recreate notification-service
docker compose run --rm --no-deps -T user-service python -m scripts.restore_list --compare - < /etc/solace/restore-list.json
```

**Repeat the last command until it exits 0**, without a list as `scripts.restore_list --no-list`. Then every service has confirmed
every erasure, also one that was under way, and with a list nothing is left of points 6 and 7. A line `state=waiting` names the
services that have not confirmed: look at their logs. An erasure that was under way at the restored time is repeated by itself
within about an hour. An account that the restored database does not know shows `no_account`, which is no error.

**9. One test page.** Tell the people on call by phone that it comes. It looks like a real page, and it is about nobody:

```bash
as_admin "$V1/users/on-call-clinicians"
docker compose run --rm --no-deps -T user-service python -m scripts.send_test_page --operator ops.jane --confirm
```

Go on when a primary has the page. The link in it works only once Caddy runs, so let them acknowledge it then.

**10. Start Caddy,** and look whether the database is backed up again:

```bash
docker compose up -d --force-recreate caddy
docker compose run --rm backup status
```

The agent takes a new base backup at once, because the database is on a new timeline. `status` fails until that is done, so
repeat it. Do not close the incident before it exits 0: until then a second loss may not be recoverable. The nightly check of
the audit trail finds that its last row is gone: do what DEPLOY.md, section 6.6, says about a restore.

**11. Tell the people, and delete the list.** Phone the clinicians and admins of point 6: they use "Forgot password" and then
set up a new second factor. Who signed in with Google links it again, but a
Google account with another address opens a new, empty account: then log in with the address of the account and the new password,
not with Google. No mail tells the patients of point 6 by itself, and no
command shows their addresses. Their old
password is refused, and "Forgot password" on the same page helps, so tell support what to answer. Tell support also about
the withdrawn consents of point 2. When the clinical lead has followed up the crises of point 3, delete the file, with those of an
earlier restore, a week after the restore at the latest:

```bash
shred -u /etc/solace/restore-list*.json
```

## The drill, every month

It proves that the backups can be restored, without touching the running stack: another project name has volumes of its
own, and `pg-restore` can only read the target. The copy holds the real data, so remove it at the end.

```bash
docker compose run --rm backup status
docker compose -p solace-drill run --rm pg-restore
docker compose -p solace-drill up -d --wait postgres
docker compose -p solace-drill exec -T postgres psql -U postgres -d solace -c "SELECT count(*), max(created_at) FROM users"
docker compose -p solace-drill rm -sf postgres
docker volume rm solace-drill_postgres_data solace-drill_pg_wal_restore solace-drill_pg_wal_spool
docker network rm solace-drill_data
```

Write down the date, `restore_seconds`, `recovered_to` and the count. It failed when the restore exits other than 0, when
`recovered_to` is more than 15 minutes older than the last change, or when the times add up to more than 4 hours. Nobody is
alerted when a drill is skipped, so put it into the calendar of the operator.

The full drill of a release (WS-05.17) runs on synthetic data only: `backup-now`, a marker row, destroy the containers
`postgres` and `pg-backup` and the volume, `restore-latest`, start, compare.

## When something is wrong

`docker compose logs pg-backup` names the cause. It never holds a key, a password or a row.

| Message | What to do |
|---|---|
| `key material does not match backup manifest: ...` | [When the keys do not fit](#when-the-keys-do-not-fit). |
| `key-ids.json ... is missing` | The secrets were rendered by an older version, or not at all. Render them again and recreate the stack; nothing is backed up until then. |
| `the target holds the backups of another database cluster` | This database was created anew (for example after its volume was deleted). Nothing is backed up until `BACKUP_TARGET_DIR` names a new, empty directory. Keep the old one: it may be what you want to restore. |
| `is not shipped: the archived ... differs, or needs another key` | Look first which of the three it is. **Two databases wrote to one target:** stop one, and give the other a target of its own. **The file on the target is older than the last key rotation:** it is good, and only it fits the base backups from before the rotation. Leave it in `wal/`; the copy that `pg-backup` still holds, in the volume `pg_wal_restore` under `kept`, is not needed and the line in the log does no harm. **Its own key cannot open it** (the key that was in use when it was written): it is damaged. Move it out of `wal/` and keep it until a restore is proved; `pg-backup` then ships the good copy that it has. |
| `is not shipped: it does not belong to the cluster of the target` | WAL of a deleted database is left in the volume `pg_wal_spool` or `pg_wal_restore`. Move that file away. |
| `the upload of ... to S3 failed` | It is repeated. Look at the instance role, the KMS key and the bucket. |
| `Postgres does not answer` | Look at `docker compose ps postgres`. |
| `... only on its own volume` | The agent could not get the last WAL from Postgres when it stopped. The data volume has the only copy: do not remove it. `pg-restore --wipe` uses it. |
| `the target time is later than the last archived change` | Choose an earlier time, or none. But when your time is after an earlier restore was made, and you gave its older `--timeline`, take neither: the message then says `Only --timeline <n> holds the target time`. Take that number, or leave `--timeline` out ([which timeline](#a-second-restore-in-the-same-incident)); after more than one restore, a wrong one included, always give the number. |
| `timeline ... does not hold the target time` | An earlier restore left that time behind, and this timeline would give its database again. Take the number that the message names. When it names none, see [a second restore](#a-second-restore-in-the-same-incident). |
| `the WAL file ... is missing, and the database is known to have gone further` | The archiving was off for a time (the agent was stopped for more than an hour), or the file was lost. Start from a newer base backup, or use `--accept-loss`. |
| `the WAL file ... cannot be decrypted` | It is damaged, or from after a key rotation. With a `--target-time` before the rotation it is not needed. Otherwise use the key of that time, or `--accept-loss`. |
| `cannot write ... to the volume pg_wal_restore` | The disk is full. See "Disk space" above. `--accept-loss` does not help, and no backup is damaged. |
| `the recovery failed` | The lines of Postgres above it name the cause. Repeat it with `--wipe`; when it fails the same way, add the `--backup-id` that the message names. |
| `... are kept in the volume pg_wal_restore` | No error: only the old data directory had these WAL files, or the only copy that can be read. `pg-backup` ships them. Until then do not remove the volume. |
| `cannot write to the volume pg_wal_spool` | The disk was full when `pg-backup` stopped. Nothing is lost: Postgres keeps the WAL that it cannot copy, but on the same disk. Free some space and start `pg-backup`. |
| `the history file ... is missing or cannot be decrypted` | A later restore was made under another key. Use `--timeline` with the number of the base backup (`timeline` in its `manifest.json`). |
| `... is not on the way to timeline ...` | A later restore went back to a time before that base backup was complete. Take another one, or `--timeline`. |
| `the present database is on timeline ..., which the target does not know` | It was restored and changed while no agent ran. With a `--target-time` the message names the timeline that holds it: take that one. Without one, choose with `--timeline` whether these changes count. For a time later than that of the earlier restore, but before the moment when it was made, take the older number: the newer one [gives the same database again](#a-second-restore-in-the-same-incident). For a time after it was made take the newer number: the older one has nothing of it. |

- After a crash of the agent the WAL waits in `pg_wal_spool` and is shipped when it is back. After a regular stop only the next
  16 WAL files do (a little over an hour), whatever waited there before. Later ones are lost for a restore, so do not stop it for long. The next start
  takes a new base backup, and `status` fails until it is complete.
- A new `BACKUP_ENCRYPTION_KEY` does not open older backups. Keep the old value for at least 35 days
  ([secrets runbook](secrets.md#rotate-a-secret)). To restore to a time before the rotation, render the old value and give
  `--target-time`. For everything up to the rotation, give `--backup-id` and `--accept-loss`: the WAL after it has the new key.
