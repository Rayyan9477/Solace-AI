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
```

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
  older base backup (the names in `base/`), and `--wipe` replaces a database that is still there. `--timeline`,
  `--accept-loss` and `--accept-key-mismatch` are for the cases in which it refuses; the message names them.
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
  episodes included. So first save the list of the accounts that were erased since then, because the restore brings them back:

  ```bash
  docker compose exec -T postgres psql -U postgres -d solace -c "SELECT user_id, requested_at FROM erasure_requests ORDER BY requested_at DESC LIMIT 200"
  ```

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
newest. Take the older number when an earlier restore went back too far, and you need a change that it left behind, or when it did
not go back far enough. Add the other `--target-time`, or none for all of it. The restore refuses when WAL is missing that the earlier one still had.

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

Start only the database, then go through the four points. **Do not start the other services before that.**

```bash
docker compose up -d --wait postgres
```

1. **Old crisis events.** Rows that waited in `event_outbox` at the restored time are sent at the first start, and page
   clinicians for crises that may be over. Look at them as in DEPLOY.md, section 6.4, and decide with the clinical lead.
2. **Erased accounts.** Accounts erased after the restored time are back. Erase each one of the saved list again before
   users can log in. Without a list, ask support which deletions were confirmed since then.
3. **Database passwords.** When one was rotated after the restored time, the roles have the old one again: run
   "Database passwords" of `secrets.md`.
4. **Revoked tokens.** Redis is not backed up. On a new host it has forgotten every revoked session, so rotate the key that
   signs the user tokens (`AUTH_PRIVATE_KEY_PEM`) and render again. Do it as after a compromise ("Rotate a secret" of
   `secrets.md`), never with `new_jwt_key`, which keeps the old tokens valid. Every user then has to log in again.

Then start everything:

```bash
docker compose up -d --force-recreate
docker compose run --rm backup status
```

The agent takes a new base backup at once, because the database is on a new timeline. `status` fails until that is done, so
repeat it. Do not close the incident before it exits 0: until then a second loss may not be recoverable.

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
| `the target time is later than the last archived change` | Choose an earlier time, or none. |
| `the WAL file ... is missing, and the database is known to have gone further` | The archiving was off for a time (the agent was stopped for more than an hour), or the file was lost. Start from a newer base backup, or use `--accept-loss`. |
| `the WAL file ... cannot be decrypted` | It is damaged, or from after a key rotation. With a `--target-time` before the rotation it is not needed. Otherwise use the key of that time, or `--accept-loss`. |
| `cannot write ... to the volume pg_wal_restore` | The disk is full. See "Disk space" above. `--accept-loss` does not help, and no backup is damaged. |
| `the recovery failed` | The lines of Postgres above it name the cause. Repeat it with `--wipe`; when it fails the same way, add the `--backup-id` that the message names. |
| `... are kept in the volume pg_wal_restore` | No error: only the old data directory had these WAL files, or the only copy that can be read. `pg-backup` ships them. Until then do not remove the volume. |
| `cannot write to the volume pg_wal_spool` | The disk was full when `pg-backup` stopped. Nothing is lost: Postgres keeps the WAL that it cannot copy, but on the same disk. Free some space and start `pg-backup`. |
| `the history file ... is missing or cannot be decrypted` | A later restore was made under another key. Use `--timeline` with the number of the base backup (`timeline` in its `manifest.json`). |
| `... is not on the way to timeline ...` | A later restore went back to a time before that base backup was complete. Take another one, or `--timeline`. |
| `the present database is on timeline ..., which the target does not know` | It was restored and changed while no agent ran. Choose with `--timeline` whether these changes count. |

- After a crash of the agent the WAL waits in `pg_wal_spool` and is shipped when it is back. After a regular stop only the next
  16 WAL files do (a little over an hour), whatever waited there before. Later ones are lost for a restore, so do not stop it for long. The next start
  takes a new base backup, and `status` fails until it is complete.
- A new `BACKUP_ENCRYPTION_KEY` does not open older backups. Keep the old value for at least 35 days
  ([secrets runbook](secrets.md#rotate-a-secret)). To restore to a time before the rotation, render the old value and give
  `--target-time`. For everything up to the rotation, give `--backup-id` and `--accept-loss`: the WAL after it has the new key.
