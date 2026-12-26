# W4 and W5 readiness (2026-12-24)

The 58 briefs of W4 and W5 checked against the code of the joined W1 to W3 work. Run order: `plan/W4-W5-order.md`; it wins where it differs.

# Area: deploy-backup


Checked read-only on 2026-12-24 against the worktree `wt/w3final` (`86d3ed2`), which joins the finished W3 tasks. No test, container or AWS call was run. **[prove]** marks a claim that comes from reading: show it in RED or GREEN. Every "Ruling" is a proposal until the controller ledgers it. WS-05.15 and WS-05.16 are not in the worktree yet.

## Order and shared files

- [integrator] **Lane 1 is 03.9 + 03.16, then 03.13, then 03.10.** 03.13 needs only the backup services and 04.13 waits for it; nothing waits for 03.10. **03.14 leaves this lane** and is built now in a worktree of its own: it needs only 03.8. The second to land rebases `docker-compose*.yml`, the generators and the pinned lists. The next line is the older text.
- **Lane 1 (Docker, one worktree): 03.9 + 03.16 as one run, then 03.10, 03.13, 03.14.** 03.16 edits the same four files as 03.9 and needs nothing from 03.13 when 03.9 hardens its fragment from the start. 03.10 needs only 03.9. Two reports, two commits.
- **Lane 2 (no Docker, can start now): 03.11.** Its "depends on 03.10" is lane order. The real dependency is 03.20, which is in the worktree.
- **05.17** needs 03.9 + 03.16 and the helpers of 05.15 and 05.16a, not 05.16 as a whole.
- **03.14 lands before WS-07.10, or in the same commit, never after it.** WS-07.10 makes strict refuse HS256, and the contract still says HS256 today: with 07.10 alone no strict service starts. The reverse is safe, because current code verifies RS256 user tokens and keeps HS256 service tokens. The plan has this edge the wrong way round.
- Shared by 03.9, 10, 13, 14, 16: `docker-compose.yml`, `docker-compose.prod.yml`, `deploy/env/env-contract.yaml`, `.env.example`, `tests/deploy/conftest.py`. 04.12 [integrator] is built at any time and lands after 03.9. `DEPLOY.md`: 03.9 and 03.11, one after the other. `src/solace_testing/e2e.py`: 05.15, 05.16, 05.17, 05.18, one after the other.
- Commands: DEPLOYREG = `tests/deploy`; BOOTSMOKE = `tests/e2e/test_w0_boot_smoke.py` in dev, then strict; DOCKER = with `SOLACE_REQUIRE_REALINFRA=1`; RENDER = `python -m deploy.env.render_env_example`. No `checkpoint.ps1`. Source `exec-state/tools/cloud/images/activate.sh` in the same command as each build.

## True for all tasks here (the briefs predate 03.7 and 03.8)

1. **Secrets are compose `configs`, not `secrets`.** Every `r.services[x]["secrets"]` in the brief tests raises `KeyError` or sees only TLS files. Use `r.secret_mounts(x)` (`{source: path}`) and `r.container_env(x)`. A new secret source is declared in **three** places: top-level `configs` of `docker-compose.yml` (inline `content`), `docker-compose.secrets.yml` and `docker-compose.prod.yml` (both `!override` with `file`). `!override` works only in the second file, so a secret of a fragment is defined in the base file too, as `ALERTMANAGER_SMTP_PASSWORD` is.
2. Each reader service has a registry row and joins `group_add: ["${SOLACE_SECRETS_GID:-1000}"]`, else `test_mvp_349_dev_secrets.py` fails.
3. YAML anchors do not cross files. Write `x-hardening` again in each fragment.
4. `ComposeProject.psql` wraps the text in `SELECT ... FROM (<sql>)`: CREATE and INSERT fail. Add `execute(sql)`. `exec` returns stdout + stderr whatever the exit code, so `assert p.exec(...).strip()` is also true for an error: add a checked variant. `run()` takes no arguments today.
5. Plain dev has no secrets directory. Use the fixture `generated_project` where a brief says `compose_project`.
6. `SECRET_READER_UIDS` and `ROOT_READERS_WITH_DAC_OVERRIDE` already contain what the backup containers need (root is the default; `pg-backup`, `pg-restore`, `backup` are listed). This closes handoffs.md:947 when the containers run as root.
7. Mark Docker tests `integration` + `e2e` (the gate in `tests/deploy/conftest.py` reads `realinfra` or `e2e`).

---

## WS-03.9 (ready-with-addenda; can start now)

**Split.** Now: everything against a local target, and the S3 branch with a stub `aws` on PATH that records its arguments. Waits for AWS (X-01, 03.11): one real upload and one restore from S3.

**Stale or wrong in the brief**
- **Replication is refused in both profiles.** Strict: the wrapper writes an hba file without a replication line (handoffs.md:73, still open; the brief thinks WS-02 did it). Dev: the image's default hba has replication for loopback only. `all` as database never matches replication. In `scripts/db/pg_tls_entrypoint.sh`:
  - required mode: add `hostssl replication postgres samenet scram-sha-256` after the `hostssl all` line;
  - optional mode: also write an hba file outside PGDATA and pass `-c hba_file=`, with the image's own rules (local trust, 127.0.0.1/32 and ::1/128 trust, `host all all all scram-sha-256`) plus `host replication postgres samenet scram-sha-256`. So an existing dev volume works too.
- **`apk` cannot reach `dl-cdn.alpinelinux.org` from this VM (the proxy refuses it).** See Ruling 1.
- `postgres-ca.crt` "in strict" cannot be written in a profile-neutral fragment: the compose secret exists only in the prod file. Define in the fragment `configs: {pg-backup-ca: {file: ${SOLACE_SECRETS_DIR:?...}/postgres-ca.crt}}`. The fragment therefore needs `SOLACE_SECRETS_DIR` with TLS files in dev too: call `generate(..., with_tls=True)`, and let `gen_e2e_env.py` write the Postgres TLS files wherever the fragment is used.
- **TLS mode:** the operator never sets `POSTGRES_SSL_MODE` in strict (it is a literal in the prod file), so a fragment that interpolates it falls back to `prefer`. Pass `ENVIRONMENT` to the container and let the script use `verify-full` for anything other than `development` or `test`.
- The fragment test expects `services.postgres` in the fragment. Mount `pg_wal_spool` in the **base** file and leave postgres out of the fragment; otherwise a later `up -d` without the fragment silently drops the mount. Use `frag["services"].get("postgres", {})`.
- The prod file **replaces** the postgres `command`. Write the archive flags in both files.
- Row `POSTGRES_PASSWORD` with source `POSTGRES_SUPERUSER_PASSWORD` belongs to `postgres` only. Add a row `POSTGRES_SUPERUSER_PASSWORD` (same source and format) for `pg-backup` and `backup`. `pg-restore` needs none: its private server uses the local socket.
- `BACKUP_ENCRYPTION_KEY` is already known to `scripts/test/gen_e2e_env.py`.

**Files (beyond the brief)**
`scripts/db/pg_tls_entrypoint.sh`, `docker-compose.secrets.yml`, `scripts/test/gen_e2e_env.py`, `infrastructure/aws-staging/DEPLOY.md` and `docs/STAGING-BRINGUP.md` (`COMPOSE_FILE` gains the fragment, the settings block gains `BACKUP_TARGET_DIR`), `docs/runbooks/secrets.md` (rotation row), `docs/KNOWN-LIMITATIONS.md`.
Pinned tests to declare: `tests/migrations/test_mvp_010_tls_real_pg.py` (exact hba rows), `tests/deploy/test_env_contract.py` (`STRICT_FRAGMENTS`, required sources), `test_mvp_349_dev_secrets.py` (`STACKS`, the declared configs), `test_mvp_352_deploy_runbook.py` (`STRICT_FILES` and "same three files", rotation table, settings block), `test_mvp_003_data_plane.py`, `tests/scripts/test_mvp_039_gen_e2e_env.py`.

**Real dependencies:** 03.7, 03.8 (in the worktree). No W2 task.

**Rulings to take**
1. **Build here.** The Dockerfile stays as planned: same `postgres:16-alpine`, `apk add gnupg aws-cli`, written as `RUN command -v gpg && command -v aws || apk add --no-cache gnupg aws-cli`. For local tests add a stand-in in `tools/cloud/images` (as for the Python base): `postgres:16-bookworm` with the postgres uid and gid changed to 70, plus a stub `aws`; that image should already contain `gpg` **[prove]**. Better, if the controller gets the host allowed for the environment: `dl-cdn.alpinelinux.org`. The real Alpine build must be proven once before the W4 exit (CI, or here with the host allowed). Cost if wrong: one rebuild.
2. **No dev default for the key.** The base content is `${BACKUP_ENCRYPTION_KEY:-}`; the generator makes one; both scripts refuse an empty key. So no known-value digest is needed in `production_guards.py`. Row: `required_in_strict: true`.
3. **`pg-backup` does not mount `postgres_data`.** It reads all it needs over SQL (`pg_control_system()`). Least access to PHI. Cost if wrong: one mount.
4. **Base backup at every agent start**, unless the newest one is younger than the interval, has the server's timeline and the same key ids, and `.enabled` was still there. Reasons: while `.enabled` is missing the archive command reports success and WAL is lost for recovery; and after a restore the cluster is on a new timeline whose `.history` file was never archived (the private server runs with `archive_mode=off`), so a second restore from the old base would silently stop at the old timeline.
5. **Refuse a foreign target.** WAL names repeat after `down -v`: a new cluster would overwrite the good WAL of the old one. If the newest manifest has another `system_identifier`, the agent logs it, pushes nothing and does not stamp the metric. The operator gives a new empty directory.
6. **What a stamp means.** `postgres_wal`: the spool is empty, `pg_stat_archiver` shows no failure newer than its last success, and Postgres answers. This also covers an idle database, which writes no WAL and would otherwise page after 20 minutes. With `BACKUP_S3_URI` set, stamp only after the upload. File mode 0644 (node-exporter reads as nobody).
7. Pruning never removes the newest complete base, even after 35 days. Keep every `.history` file. `BACKUP_S3_URI` without `BACKUP_KMS_KEY_ID` stops the agent. `BACKUP_TARGET_DIR` is `required_in_strict`, `services: [compose]`, with an example.
8. `solace-restore` returns 2 when `pg_isready` gives 0 **or 1** (starting up counts as running). `--wipe` prints that postgres must be stopped first.

**Traps**
- `/work` holds a plaintext base backup. Empty it at start and in an EXIT trap; mode 0700.
- `test ! -f` in the archive command fails for good if the server crashes after the `mv`. The agent's next push removes the file and frees it: do not "fix" this with an overwrite.
- Remove `restore_command` and the recovery lines from `postgresql.auto.conf` after promotion.
- A `--target-time` after the last archived WAL is a FATAL in PG 16: say so in the message.
- `with_fragments` must change the fixture's own project (files, profiles), or teardown leaves volumes behind and fails the test. The throwaway reader of `textfile` can use `postgres:16-alpine`; no busybox pull.
- S3 sync excludes `*.part` and `.base.lock`, and never uses `--delete`.
- Password file for `pg_basebackup`: a 0600 pgpass file on a tmpfs, never an argument or `PGPASSWORD` on a command line.
- **Runbook, before the stack starts on a restored database:** (a) look at waiting orchestrator rows in `event_outbox` (DEPLOY.md 6.4), or old crises are paged again; (b) a restore to an earlier point brings back accounts erased after it: repeat those erasures; (c) if a database password was rotated since the backup, run "Database passwords" of `secrets.md` before the apps start; (d) Redis is not backed up: on a new host it has forgotten every revoked token, so rotate the token signing key (`AUTH_SECRET_KEY`; after 03.14 the user key) before the apps start. State the 35-day erasure lag (D-24).

**Hand-offs:** 73 (replication rule), 947. Make `/textfile` mode 1777 (or group 1000): user-service writes its audit file there later (CR-13), and each writer replaces only its own file.
**Proof:** the brief's file (unit, Docker), DEPLOYREG, `tests/migrations` (Docker), `tests/scripts`, BOOTSMOKE with the fragment. New unit tests for the scripts can run on the host with the real `gpg` and stub `pg_basebackup`/`psql`: second start after a gap, foreign system id, failing upload, prune keeps the last base. One Docker case more than the brief: **restore twice** (rulings 4 and 5).

---

## WS-03.16 (ready-with-addenda; same run as 03.9)

**Stale or wrong in the brief**
- Depends on 03.13 and 03.10 only for the anchor and exit 3. Exit 3 passes through from `solace-restore`; the anchor sits in the fragment from 03.9 on. When 03.13 comes it only has to recognise the service.
- handoffs.md:782 asks for `/app/docker/entrypoint.sh` before `exec`. **It does not apply here**: this image has no such script, and the scripts read `/run/secrets/*` themselves, so `exec` and `run` both work.
- The `backup` service needs its own registry rows (`BACKUP_*`, `POSTGRES_SUPERUSER_PASSWORD`, `ENVIRONMENT`), or the contract test fails for profile `*`.
- `run --build` on a service without `build` is harmless, but the image must exist: the tests start `pg-backup` first.

**Files (beyond the brief):** `deploy/env/env-contract.yaml`, `.env.example`, `tests/deploy/test_env_contract.py` (render with profiles `ops`, `restore`).

**Rulings to take**
1. `restore-latest` picks the newest base that has a **complete** manifest. A directory without `manifest.json` is an interrupted backup: skip it and print its id.
2. `age-metric` keeps the rule "only older", and does nothing but exit 1 when no metric file exists. It never invents a stamp.
3. `status` exits 1 when a store has no stamp.

**Traps**
- The lock directory is on the target. `pg-restore` mounts the target read-only and must not need it. Test the break of a stale lock with a changed mtime.
- busybox `date`: use `date -u -d @<seconds> +%Y-%m-%dT%H:%M:%SZ`. **[prove]** in the real image and in the stand-in.
- The running agent rewrites the metric within 30 s, so `age-metric` needs `pg-backup` stopped. Say so in the runbook; WS-05.18 relies on it.

**Hand-offs:** 782 (tick with the reason above).
**Proof:** the brief's file, `test_mvp_037_backup_restore.py` (Docker), DEPLOYREG.

---

## WS-03.10 (ready-with-addenda; after 03.9)

**Split.** Now: all of it, with throwaway keys. Waits for the owner: the real recipients and custodians (X-07).

**Stale or wrong in the brief**
- `test_every_environment_file_is_also_encrypted_to_escrow` builds its document from `file_secret_sources(registry)` without a profile. That contains the two development-only keys, which the check rejects, so `problems == []` can never hold. Use `file_secret_sources(registry, "strict")`.
- `KEY_MATERIAL` lacks `AUDIT_HMAC_RETIRED_KEYS_JSON` and `USER_SERVICE_FIELD_ENCRYPTION_KEY`. Take the list from the registry (not retired, one of these names), so that 03.15 can retire the old Fernet names without breaking the escrow. The per-service names appear with 03.14; until then skip what the registry does not have.
- The default list is `deploy/secrets/escrow-recipients.txt` in the repository, not the rendered secrets directory. `.gitignore` already admits it.
- `render` writes registry sources and TLS files only and drops the rest: `key-ids.json` must be written into the **new** directory before the swap, on every render.
- Plain dev has no `key-ids.json`: the fragment needs `SOLACE_SECRETS_DIR` anyway (03.9).
- Exact equality breaks a normal rotation: a new master key has another fingerprint, although `ENCRYPTION_RETIRED_KEYS_JSON` still opens the backup. See Ruling 2.

**Files (beyond the brief)**
`scripts/test/gen_e2e_env.py` (writes `key-ids.json` in strict), `infrastructure/aws-staging/DEPLOY.md` (section 5, `--check`), `tests/deploy/conftest.py` (`render`, `strict_env_file`: write the file, or `missing_secret_files()` reports it).
Pinned tests: `tests/deploy/test_mvp_348_secrets_store.py` (exact file sets, `--check` cases, the runbook commands that run in the container: the creation rule gets a second recipient), `test_mvp_349_dev_secrets.py` (`declared ==`, generator targets), `test_mvp_352_deploy_runbook.py` (commands of sections 5 and 6), `tests/build/test_d07_sops_tree_hygiene.py` (only if the planned-file list changes), `tests/scripts/test_mvp_039_gen_e2e_env.py`.

**Rulings to take**
1. **`pg-restore` mounts `key-ids.json`, not the keys.** The render writes both in one atomic swap, so the ids are as good, and a restore container then holds only `BACKUP_ENCRYPTION_KEY`. It also avoids an HMAC in busybox. Mount it at `/run/solace/key-ids.json`: it is no secret and must not count as a secret mount. Deviation from the brief; cost if wrong: one mount list.
2. **What refuses.** Exit 3 for keys that data needs: backup key, master key, search salt, audit key, Fernet keys, field key. For the master and audit key the host also passes when the backup's fingerprint is among its retired keys: `key-ids.json` keeps the flat names of the brief plus one entry `retired` with the fingerprints of the pairs in the two retired-key files. A signing key (`AUTH_PRIVATE_KEY_PEM`, `SERVICE_TOKEN_*`) only prints a warning: no stored data needs it. Amend the brief's `set(ids) ==` assertion for the extra entry.
3. `ENCRYPTION_KEY_ID` (a setting, not a secret) goes into `manifest.json` in clear: a restored host with another id cannot open the rows. Mismatch with neither the active nor a retired id: exit 3.
4. In strict the agent refuses to back up when `key-ids.json` is missing or `{}`. An empty optional key gets the id `""`.
5. Every rotation ends with a fresh base backup (03.9 Ruling 4 does it at the recreate). Old backups stay encrypted with the old backup key, so the escrow bundle and `deploy/secrets/history/` keep it for at least 35 days. Write this into the rotation table.
6. The check requires at least one recipient that is not in the escrow list, and fails when the list is missing or empty.

**Traps**
- `export_bundle` with a SOPS source needs the pinned `sops`, so it runs in the tools image. That image has `cryptography` but no repository code: run it with `/src` mounted, as `render_secrets` does.
- `test_no_age_private_key_or_secret_store_call_in_the_tree` reads the runbooks and `deploy/`: do not write the forbidden words, not even to say "never".
- The escrow private PEM never enters the repository or a log. The CLI writes it only to a new 0400 file and prints the path.
- `with_regenerated_secrets(keep=...)` must also rewrite `key-ids.json` and keep the project name.

**Hand-offs:** 947.
**Proof:** the brief's two files, `test_mvp_348_secrets_store.py` (Docker), `test_mvp_037_backup_restore.py` and `test_mvp_037_backup_cli.py` (Docker), `tests/build`, `scripts/ci/secret_scan.py`. Add: a backup taken before a master-key rotation restores after it.

---

## WS-03.11 (ready-with-addenda; can start now, beside the others)

**Split**
- **Now, without AWS:** template, guard rules, policies, boundary, DEPLOY.md, tests, cfn-lint.
- **Also take the host half of CR-13 (WS-09):** a systemd timer that runs `docker compose exec -T user-service /app/docker/entrypoint.sh python -m solace_security.audit_runtime verify --textfile /textfile/solace_audit.prom` nightly. The unit starts only when the stack runs; tip rules in handoffs.md:590.
- **Waits (X-01, the domain):** publishing the policies and the new boundary version, creating the stack, DNS, the alarm mail confirmation, the real S3 upload.

**Stale or wrong in the brief**
- There are now **two** attached policies and a **permissions boundary**. The boundary does not allow `s3:ListBucket` or any CloudWatch action, so the brief's role permissions would be cut off without an error. Extend `solace-staging-boundary` in DEPLOY.md 0.1.
- Ingress needs `ec2:AuthorizeSecurityGroupIngress` and `ec2:RevokeSecurityGroupIngress` with the Project resource tag; `test_d25_aws_access.py` pins their absence today.
- `python -m cfnlint` does not exist in the installed version. Drop `test_cfn_lint_passes`; `test_cfn_lint_reports_nothing` already covers it.
- `TagOnCreate` allows only `RunInstances` and `CreateSecurityGroup`: `CreateVolume` and `AllocateAddress` have to be added.
- **"Noncurrent expiry 35 days" never removes a current object.** The agent does not delete in S3, so backups would stay for ever, against D-24. Add `ExpirationInDays: 35` and `NoncurrentDays: 1`, and test it.
- cfn-guard is in neither `Makefile` nor CI. The skip stays; WS-01.13 owns that half and waits for the rules file.

**Files (beyond the brief)**
`tests/deploy/test_d25_aws_access.py`: `SCOPES`, `_deployer()` (three documents), the boundary table, `test_instance_role_holds_nothing_beyond...`, `Conditions ==`, `(policy,) = ... BucketPolicy` and the bucket get/put lists (now two buckets), the create-policy names, `test_the_revocation_looks_for_everything_the_deployer_can_create` (volumes, addresses, keys, topics, records), and the ASCII test for the new JSON. Change each to the new exact value; do not loosen one to a subset.

**Rulings to take**
1. **No `CloudWatchAgentServerPolicy`.** Every container reaches this role (hop limit 2), and that policy also writes logs and reads parameters. Use an inline policy with `cloudwatch:PutMetricData` only, on condition `cloudwatch:namespace = SolaceStaging`. Change the brief's assertion. `AttachRolePolicy` then stays limited to SSM core.
2. The role gets no delete, no `s3:BypassGovernanceRetention` and no `PutObjectRetention`. A stolen role can read only gpg-encrypted objects and cannot shorten the lock.
3. `BackupKmsKey`: the account root administers it; the role uses it only through S3. The deployer may create a key only with the Project tag and gets no `kms:ScheduleKeyDeletion`.
4. **Pin `LatestAmiId` on every update** (runbook: pass the value in use). It resolves to a new image at each update and would replace the host. The volume attachment then fails, because the old host still holds the volume.
5. `OnCallEmail` has no default and an address pattern. `AllowedHttpCidr` keeps the plan's default: the certificate check needs port 80. The banner "synthetic data only" stays.

**Traps**
- Alarms match exact dimensions. Configure the agent with `append_dimensions` InstanceId, `drop_device: true` and `aggregation_dimensions` `[["InstanceId"],["InstanceId","path"]]`; use the same in the alarms. Missing data counts as breaching for memory and disk, or a dead agent looks healthy.
- UserData: the agent comes from `dnf install amazon-cloudwatch-agent`, no new download URL (`test_no_download_skips_the_checksum` counts them). Mount the data volume **before** the `docker` start; `blkid` before `mkfs`; the attachment arrives after boot, so wait with a limit and stop on failure. A host that writes PHI to the root disk is the failure to avoid.
- UserData is inside `Fn::Sub`: shell variables as `${!NAME}`. `touch /opt/solace-staging-ready` stays the last line. Size is fine (2.5 KB today).
- Volume zone: `!GetAtt Instance.AvailabilityZone`; the volume ID cannot be used in UserData (circular).
- Object lock needs versioning and can only be set at creation.
- The stack name decides the bucket name; the policy admits only `solace-staging-*`.
- Text such as "no inbound ports" in the template description and the group description is now wrong. ASCII only.
- `/var/lib/docker` on the data volume does not include the backup target: `BACKUP_TARGET_DIR` stays on the root volume as a cache for S3, and the runbook says it is no backup by itself.

**Hand-offs:** 555, 556, 557 (answered: the boundary exists), 561, 562, 590 (with the timer).
**Proof:** the brief's file, `test_d25_aws_access.py`, `test_mvp_352_deploy_runbook.py`, DEPLOYREG.

---

## WS-03.13 (ready-with-addenda; after 03.9, 03.16; before 04.13)

**Stale or wrong in the brief**
- Hand-offs 783 and 946 say the same as the brief: postgres, redis, weaviate and the backup containers keep `DAC_OVERRIDE`. Caddy does not need it: its hash file is owned by root in strict and group-readable in dev.
- The third fragment service `backup` (03.16) belongs in `ALLOWED_CAPS`; render with profiles `restore`, `ops` and `vector`.
- `alertmanager` is WS-04's ([integrator] 04.13, now in its section). The strict stack always runs it, so leave a hand-off, not a silent gap.

**Files:** as in the brief, plus `src/solace_testing/e2e.py` or `docker-compose.test.yml` only if the overlay stops working (it adds keys to app services; `OVERLAY_ALLOWED_KEYS` pins which). The app services take the hardening through `x-app-service`; `migrate` and the infra services merge the anchor themselves.

**[integrator] The compose half of CR-13 is here**, not in 03.14: `solace_textfile_metrics:/textfile` in the strict user-service, because this task decides which paths of a read-only container stay writable. Declare the volume at the top level of `docker-compose.prod.yml` too (the backup fragment is not always loaded). 03.9's agent makes `/textfile` mode 1777; without the agent uid 1000 cannot write there, so let the test cover the volume with the agent running.

**Rulings to take**
1. The hardening sits in the base file, so dev runs confined too and finds problems first.
2. `mailhog` and `kafka-ui` (dev profile) get the anchor as well; if one does not start with it, leave that one out and say so.
3. A service that turns out to write a file gets a tmpfs for that path. Never drop `read_only`.

**Traps**
- Reading the code I found no file write in the nine services, and the images set `PYTHONDONTWRITEBYTECODE=1`. Prove it with one full chat turn, not only `/ready`: libraries may write on first use.
- `redis:7-alpine` steps down in its own entrypoint. If it needs `SETPCAP` or refuses under `no-new-privileges` **[prove]**, add that one capability to the allowed set with a comment.
- `cap_add` lists of several files append. Set them once, in the base file.
- `pids_limit` and `deploy.resources.limits.pids` must not both be set.
- The host needs at least 2 CPUs, because Docker refuses a limit above the host's count.
- The strict test's label check: write `"true"` as a quoted string.

**Hand-offs:** 783, 946.
**Proof:** the brief's file, DEPLOYREG, BOOTSMOKE dev and strict, `test_mvp_037_backup_restore.py` and `test_mvp_037_backup_cli.py` (Docker), `tests/deploy/test_mvp_118_redis_auth.py` (Docker), one crisis turn with a page in strict (`tests/e2e/test_w1_crisis_alerting.py`).

---

## WS-03.14 (ready-with-addenda; [integrator] own worktree, can start now; lands before or with WS-07.10)

**Stale or wrong in the brief**
- "Depends on 07.10" is not real: it only wanted the script. See Ruling 1.
- **The runbook test of the brief contradicts a pinned test.** `test_no_documented_command_prints_a_secret` forbids `generate_jwt_keys` in `secrets.md`. The runbook already creates the user key without a plaintext file (`new_jwt_key`).
- The registry refuses the source names: `_NAME` allows no dot and no lower case. Widen it for `source` only. A `derive` template cannot do it either: `string.Formatter` reads the dot as an attribute.
- **Compose cannot interpolate `${SERVICE_TOKEN_PRIVATE_KEY_PEM.user-service:-}`,** and an env file cannot carry the name. The base content of these nine is a plain `"\n"`. So plain dev has no service keys and keeps HS256; keys exist only in generated dev files and strict.
- `AUTH_PUBLIC_KEYS_JSON`, `AUTH_ACTIVE_KID` and `SERVICE_TOKEN_PUBLIC_KEYS_JSON` are computed from private keys, so nobody can write them into the settings file. They become derived **files** (`_FILE`), although they are public.
- Strict: `AUTH_ALGORITHM: RS256` and `AUTH_ACCEPT_LEGACY_HS256: "false"` are literals in the prod file, so no env file can weaken them.
- `AUTH_PRIVATE_KEY_PEM` is optional today (registry, gate script, header list, runbook list, `OPTIONAL` in the test). In strict it becomes required, or user-service quietly signs HS256 and every other service refuses its tokens (`identity_wiring.py` catches the error and falls back; WS-08.19 removes that).

**Files (beyond the brief)**
`deploy/env/registry.py` (source names, a new derive kind such as `derive: rsa-public-keyset`, `secret_values_for_render`), `docker-compose.secrets.yml`, `scripts/test/gen_e2e_env.py` (rules for the keys; `AUTH_PRIVATE_KEY_PEM` leaves `UNSET`), `src/solace_testing/e2e.py` (`_SECRET_NAME_RE` does not match the new names, so the leak scan would miss nine private keys), `docs/STAGING-BRINGUP.md` section 2, `docs/runbooks/secrets.md`.
Pinned tests: `tests/deploy/test_mvp_349_dev_secrets.py` (mount target equals source name, optional list, blank rules, `DERIVED`), `test_mvp_348_secrets_store.py` (file sets, owners, runbook commands), `test_mvp_352_deploy_runbook.py` (rotation table, signing-key row, settings block), `test_env_contract.py`, `tests/scripts/test_mvp_039_gen_e2e_env.py`, `tests/solace_testing/test_mvp_039_e2e_helpers.py`, `tests/e2e/test_w3_secrets_injection.py` (path per row).

**Rulings to take**
1. **Keys go from memory into the SOPS file**, by a `new_signing_key NAME` shell function next to `new_jwt_key`; no temporary directory. Stronger than the brief. Rewrite the brief's runbook test: it checks that function, the source names and `sops.yaml`, and that `generate_jwt_keys` stays out. The WS-07.10 script keeps its `--out-dir` for local use.
2. **The kid of the user key is derived:** the first 16 hex characters of the SHA-256 of the public key. So `AUTH_ACTIVE_KID` always fits the key, and the operator sets nothing.
3. Old tokens during a routine rotation: an optional file secret `AUTH_RETIRED_PUBLIC_KEYS_JSON` (`{kid: public PEM}`), merged by the render into the derived keyset; empty after a compromise. Service tokens live 5 minutes and the whole stack is recreated together, so service keys need no overlap.
4. `AUTH_SECRET_KEY` stays required: service tokens are HS256 until 07.10, and WS-08.19 decides about the rest.
5. **Requests that this task lands** (all addressed to "env contract and compose owner"): `ORCHESTRATOR_MEMORY_NODE_TIMEOUT_SECONDS` (default 3, handoffs 606 and 607). `LLM_ASSESSOR_TIMEOUT_SECONDS` (208) is already registered and set: tick it. Of the other plans' request tables only WS-07's row is W4 work for this task ([integrator] the compose half of CR-13 went to 03.13). **Removing** dead names (84, 606, 610, 686, 798) is WS-03.15: do not mix it in here.

**Traps**
- `generate` and SOPS use different forms: files carry real line breaks (the brief's test loads them raw), SOPS and env files carry `\n` escapes. The render normalises before it derives.
- Each strict render makes ten RSA keys, about a second each. Cache the values in the `render` fixture, or DEPLOYREG doubles.
- The gate script reads `/run/secrets/[A-Z0-9_]*`: the **mount target** has no dot, so it works. The nine files need the owner 1000; isolation comes from the mount alone.
- Never log a keyset. A blank `SERVICE_TOKEN_PRIVATE_KEY_PEM` must mean "no key": tell the builder of 07.10.
- Every signed-in user must log in again after this lands.

**Hand-offs:** 208, 606, 607; from 03.8: "Owner of scripts/generate_jwt_keys.py" stays with 07.10.
**Proof:** the brief's file, DEPLOYREG (with Docker for 348), `tests/scripts`, `tests/solace_testing`, then strict BOOTSMOKE plus `test_w3_secrets_injection.py` and `test_w1_crisis_alerting.py`: login, a chat turn and a page to a provisioned clinician, because every token changes. A dev run must still sign HS256.

---

## WS-05.17 (ready-with-addenda; after 03.9 + 03.16; helpers of 05.15 and 05.16a)

**Stale or wrong in the brief**
- "Written red" makes no sense in this order: 03.9 and 03.16 are in first, so there is **no manifest entry**. RED is the missing module and one run on a stack without the fragment. Run it green.
- "wal-g" in the gate line: 03.9 uses `pg_basebackup` and gpg.
- `COMPOSE_FILE` list: adding the fragment "when present" to every profile builds and starts `pg-backup` in each dev run. See Ruling 1.
- `e2e.env` lacks `BACKUP_TARGET_DIR`: set it to `<run dir>/backup-target` in `gen_e2e_env.py` (not the registry example).
- The run directory is deleted at teardown, so the report disappears. Print the JSON (ids, times and booleans only) at the end, and let the builder copy it into the ledger.

**Files (beyond the brief):** `scripts/test/gen_e2e_env.py`, `tests/scripts/test_mvp_039_gen_e2e_env.py`, `tests/solace_testing/test_mvp_039_e2e_helpers.py` (compose file list), `tests/scripts/test_mvp_039_restore_drill_args.py`. `tests/e2e/expected_failures.yaml` only if a run shows a real owner for a failing hop.

**Real dependencies:** 03.9, 03.16. From W3: 05.15 (`seed_user_everywhere`, `audit_verify`), 05.16a (accepted consents, or the seeding chat gets 403), 09.16 (verify command, in the worktree). 05.16 as a whole only shares the lane. 03.10, 03.13 and 03.14 may land before or after; repeat the drill once at the W4 barrier with all of them.

**Rulings to take**
1. The fragment joins the strict profile only. WS-05.18 needs it there too.
2. The driver never calls `pg_switch_wal`. RPO is real: time of destruction minus the newest recovered marker row. Expect up to 330 s.
3. `rto_seconds` runs from the start of the restore to `/ready` on all nine services.
4. The key-material check of 03.10 stays on: the drill never uses `--accept-key-mismatch`.
5. Checks compare marker rows (by id), not whole tables: `last_login` and audit rows go on changing. Compute the checksums as the superuser, and first assert that each table has at least one row, or the comparison proves nothing.

**Traps**
- Published ports are chosen by Docker and **change** after stop and start. Read them again, and update the `edge_url`, `edge_auth_url`, `mailpit_api` and `fake_llm_control` of the shared `e2e_stack` object in the test after the drill, or every later test in the session fails.
- Remove `pg-backup` and `postgres` before the volume. After `docker volume rm`, run `restore-latest` **before** any `up`: an `up` starts an empty cluster, and the restore then rightly refuses.
- Strict has no LLM: chat answers from templates. Crisis rows come from `CRISIS_PHRASES` in `tests/e2e/crisis_phrases_e2e.py` (ids only in reports).
- Audit: record the tip before the destruction. A verify with `--expect-tip` needs a tip that was already archived. Command: `exec -T user-service /app/docker/entrypoint.sh python -m solace_security.audit_runtime verify`.
- "The profile decrypts through the API" needs a login after the restore. Redis kept its data, so an older session may still work; do not rely on it.
- Pages may arrive again for rows that were pending in the outbox at the archive point. Expect that; do not count pages exactly.
- `pytest.mark.timeout(5400, func_only=True)`, and `pytestmark` as in the other suites. Files in the backup target belong to root: the harness cleanup must not fail for a non-root user.
- In this VM the image needs 03.9 Ruling 1; the harness drops the policy variable, so use the `docker` shim of `activate.sh`.

**Hand-offs:** none by id. handoffs.md:584 gives the verify command.
**Proof:** `tests/scripts`, `tests/solace_testing`, the drill in strict production, then all of `tests/e2e` in strict in one session (this proves the port trap).

---

## Work no task owns

- **The Alpine build of `solace/pg-backup`** cannot be proven here while `dl-cdn.alpinelinux.org` is refused. Allow the host for the environment, or prove it in CI before the W4 exit.
- **CR-13 of WS-09 (nightly audit verify) is addressed to WS-03 and in no brief.** Split: [integrator] 03.13 mounts `solace_textfile_metrics` at `/textfile` in the strict user-service (with `/textfile` writable for uid 1000, which 03.9's agent sets up); 03.11 adds a systemd timer in UserData. It is not urgent for the alert: `audit_chain_verifier` in user-service already sets the same metric once a day. The timer adds the tip that survives a restart (handoffs.md:590 has the rules for storing it).
- **Hardening of `alertmanager`** and of the W4 fragment services: [integrator] 04.13 (alertmanager), each other one with the task that adds it.
- **The monthly restore drill after launch** is a line in a runbook. Nobody is alerted when it is skipped.
- **A repeat of erasures after a restore to an earlier point:** a runbook step only. WS-14.F3 repeats at 1 h and 23 h and does not cover it.
- **Edges to change in `schedule_dag.json`:** drop 07.10 to 03.14 and add 03.14 to 07.10; drop 03.13 to 03.16, 03.13 to 03.14, 03.10 to 03.11 and 05.16 to 05.17 (keep file mutexes); add 03.16 to 05.17.

# Area: deploy-gates-docs

Checked against the code of scratchpad/wt/w3final (2026-12-24). No test run. One import-only scan of env readers.

Applies to all: Windows commands in the briefs (D:\..., checkpoint.ps1) become the CLAUDE.md commands; no git writes. UNIT = `.venv/bin/python -m pytest <path> -o "addopts=" -p no:logging -q` with PYTHONPATH="$PWD:$PWD/src" ENVIRONMENT=test. DEPLOYREG = tests/deploy.
[integrator] Docker Hub's sign-in refuses this VM since 2026-12-24 16:50 UTC; the same digests come from `mirror.gcr.io` (ledger). Use it for the digests of 03.17 and for the new images of 04.12 to 04.14, and compare the digest, not the tag.
Order and shared files: ci.yml, Makefile, ci_local.py: 01.10 -> 01.13 -> 01.11 (one lane). 03.12 (Caddyfile) can run now. 03.18+01.12 are one short run. Compose files are shared with 03.9, 03.13, 03.14, 03.16, 04.12-14: whoever lands second rebases.

## WS-03.12 (ready-with-addenda; can start now; 03.6 is done)
Stale:
- The Caddyfile has no `rate_limit` text or comment any more (WS-03.5 rewrote it). `test_no_false_rate_limit_claim` passes at once; RED comes from the other tests.
- There are THREE app proxies: notification-service:8003 (route `/api/v1/notifications/crisis-alerts/*`), orchestrator-service:8000, user-service:8001. All three get `transport http { dial_timeout 5s  response_header_timeout 30s }`.
Traps (follow literally):
- Do NOT use a `(limits)` snippet. The brief's test counts raw text: `request_body { max_size 1MB }` >= 2 and `response_header_timeout 30s` >= 2. A snippet gives 1. Write `request_body` once in each of the two app sites and `transport` in each proxy.
- `request_body` goes at site level (next to `import security_headers`), never between `import never_routed` and `reverse_proxy` (test_mvp_250::test_both_sites_import_never_routed_first_inside_a_route).
- `transport` is the LAST subdirective of each proxy block: test_mvp_250::_proxy_block stops at the first closing brace on its own line.
- The one-line pointer to the app limiter must not contain the string `rate_limit` (so no file path `rate_limit.py`). Write "the app limiter (solace_security, IF-04)".
- Grafana/Jaeger sites: leave unchanged.
- response_header_timeout 30s is above ORCHESTRATOR_TURN_TIMEOUT_SECONDS=20; keep that order.
Rulings: a body over 1MB gets 413 at the edge before any screen; accept (same class as R-16; no chat payload is near it) - cost if wrong: one number. WebSocket streams must survive read_body 30s: prove with a connection held more than 40 s through the dev edge, or through the running-edge test - cost if wrong: chat drops.
Files: Caddyfile, tests/deploy/test_mvp_115_caddy_limits.py.
Proof: new file (unit + realinfra with caddy:2.8-alpine), tests/deploy/test_mvp_250_caddy_edge.py, test_mvp_042, test_mvp_117, test_mvp_349, DEPLOYREG.

## WS-03.18 (ready-with-addenda; the code is already done by WS-03.F3)
Stale:
- docker-compose.yml sets `KAFKA_AUTO_CREATE_TOPICS_ENABLE: "false"` in every profile. The brief's `dev == "true"` is wrong.
- Do NOT add the line to docker-compose.prod.yml: tests/deploy/test_ws03_f3_no_topic_auto_creation.py::test_no_compose_file_turns_topic_auto_creation_on_again requires exactly one such line, in the base file.
- The WS-06 entry check is met (ensure_topics at plane start; handoffs.md line 368 ticked).
Ruling: close on test_ws03_f3 (it renders dev and strict) plus the 01.12 test; no new deploy test, no compose change - cost if wrong: one test file.
Files: none (tracker note only). Real dependency: none (the plan's 03.17 is not needed).
Proof: tests/deploy/test_ws03_f3_no_topic_auto_creation.py (unit cases).

## WS-01.12 (ready-with-addenda; can start now; same run as 03.18)
Stale:
- `test_mvp_269_strict_overlay_disables_topic_auto_create` as written raises KeyError: prod.yml's kafka has no `environment`. Read the merged strict render instead (hand-off, handoffs.md line 390): `from tests.deploy.conftest import registry, render  # noqa: F401`, then assert `render("strict").services["kafka"]["environment"]["KAFKA_AUTO_CREATE_TOPICS_ENABLE"] == "false"`.
- Retention and legacy registry are done: SAFETY and USERS are 604800000; TopicManager.register_solace_topics builds from TOPIC_CONFIGS.
- All cases pass at once. RED evidence = a temporary mutation in the worktree (base value "true"; SAFETY retention changed), then revert.
Files: tests/build/test_mvp_269_topic_registry.py.
Proof: that file, tests/build.

## WS-01.10 (ready-with-addenda; build now; real image scan waits for CI or the owner's machine)
Real dependencies: 01.8/01.9 done. `test_mvp_355_compose_images_are_digest_pinned...` needs 03.17's pins: put 03.17 part A in the same lane, first.
Stale / corrections:
- scripts/ci/accepted_vulns.yaml exists: 19 entries, all expire 2027-01-31 (inside 90 days).
- Ledger ruling (progress.md line 23): cryptography 48+ is upgraded in this task. requirements.in pins 46.0.7; fixes need 50.0.0. Do it as its own last step: recompile both locks, run solace_security, solace_infrastructure and user-service suites (PHI encryption, JWT, Fernet), then drop the four cryptography entries. Never re-sync the shared .venv while other lanes run: use a separate venv. [integrator] 12.13 (W5) also recompiles both locks, to drop flashtext: land it first and start this step from its locks, so that they are compiled one after the other and every image is rebuilt once. If 50.x does not resolve or a suite fails, keep the entries, record a Ruling; the gate still passes.
- CI job: runners do not share images. The `supply-chain` job must itself run `build_images.py --all --tag ci`; `needs: [images]` only orders it.
- The job must also run `uv pip sync --system --require-hashes requirements-dev.lock`: tests/build/test_mvp_038_ci_workflow.py::test_mvp_038_installs_only_from_the_hashed_dev_lock checks every job except `plan`.
- pip-audit findings carry no severity: give them one that always gates. Match an acceptance by id OR alias and canonical package name (as test_mvp_359 does). An audit or scan that cannot run, or gives an unreadable report, fails the gate.
- IMAGES has 10 entries including migrate. Third-party images are not scanned by this brief.
Cloud: Trivy's DB download (ghcr.io layers) is likely refused (X-14). Unit-test the pure functions with fixture JSON, run `audit` and pip-audit SBOM for real, and leave `scan`/image SBOM to the CI job. Say so in the report.
Rulings:
- Trivy gets a `docker save` tar mounted read-only (`trivy image --input`), not the Docker socket - cost if wrong: slower scan.
- The gate stays as briefed (every HIGH/CRITICAL, fixed or not). A base-image CVE may be accepted with target `solace/*` (document it in the yaml header; test it) - cost if wrong: an image-specific finding is covered by a shared entry.
- First real scan findings are recorded by the controller as dated entries (owner `controller`, at most 90 days), each with a Ruling; nothing is auto-accepted by code.
Files: scripts/ci/supply_chain.py, .github/dependabot.yml, scripts/ci/accepted_vulns.yaml, .github/workflows/ci.yml, Makefile, scripts/ci/ci_local.py, tests/build/test_mvp_113_supply_chain.py; for the upgrade requirements.in, requirements.lock, requirements-dev.lock.
Proof: tests/build (incl. test_mvp_005, _038, _359), `supply_chain.py audit` and `gate`.

## WS-03.17 (ready-with-addenda; part A now, part B after 03.9 and 03.16)
Real dependencies: the plan's 03.14, 03.16, 02.1 are lane order. Only the backup half needs files that do not exist yet (docker-compose.backup.yml and deploy/backup/ come from 03.9/03.16).
Part A (now): pin postgres, redis, zookeeper, kafka, weaviate, caddy, prometheus, grafana, jaeger, mailhog, kafka-ui in docker-compose.yml (and any `image:` in prod.yml) and alertmanager in docker-compose.observability.yml (brief misses it; strict runs load that file). postgres = scripts.db.images.POSTGRES_IMAGE exactly.
Part B (after 03.9/03.16): backup fragment and Dockerfile ARG/FROM; add docker-compose.backup.yml to FILES and to the render cases.
Corrections:
- Test FILES = every docker-compose*.yml that exists (glob), so images added later by 04.12-14 (node-exporter v1.8.2, loki 3.1.1, autoheal 1.2.0) are caught.
- Hand-off handoffs.md line 877: Weaviate 1.26.1 is too old for client 4.19.2 (needs 1.27.0+); strict memory-service with Weaviate on does not start. This overrides "do not change the tag": move to a 1.27.x tag with digest and boot the vector profile once.
- `import subprocess` in the new test; the `render` fixture with fragments for a missing file fails, so part A omits `fragments`.
Pinned tests that break, fix them in the same change:
- tests/deploy/conftest.py `CADDY_IMAGE` = the pinned ref (test_mvp_250 line 109 compares equality).
- tests/bootstrap/test_mvp_036_alert_rules.py lines 199 and 252 (alertmanager tag) and lines 33/238 of test_mvp_036_prometheus_scrape.py / alert_rules (use the same pinned ref, so CI runs what compose runs).
- Unaffected: solace_testing/realinfra._image_refs takes literal refs with digests; its inline-YAML tests do not read the real files.
Ruling: index digests (multi-arch) from `docker buildx imagetools inspect` or local RepoDigests; record each tag -> digest in the ledger; never guess one.
Files: docker-compose.yml, docker-compose.prod.yml, docker-compose.observability.yml, tests/deploy/conftest.py, the two bootstrap tests, tests/deploy/test_mvp_355_image_pins.py; part B: docker-compose.backup.yml, deploy/backup/Dockerfile.
Proof: new file (unit + pull), DEPLOYREG, tests/bootstrap alert/scrape files, tests/build/test_mvp_113 (compose case), one dev boot smoke.

## WS-01.13 (ready-with-addenda; build now; CI job green only with 03.11's guard file)
Real dependencies: infrastructure/aws-staging/guard/solace-staging.guard does not exist (03.11, which follows 03.10/03.9 in the plan). The template exists and cfn-lint==1.51.5 is in the dev lock. 01.10 is lane order only (same files). No AWS access is needed: lint only.
Corrections:
- The brief's tests pass without the guard file (`commands()` only builds paths). Add: `run` returns 1 under --require-guard when the rules file is missing (fail closed); without the flag it prints SKIP.
- The `iac` job does the uv sync line (test_mvp_038 requires it).
- cfn-guard version and SHA-256 must come from the real release asset. If github.com downloads are refused here, leave nothing guessed: land script, make target, ci_local stage and tests; the `iac` job and its test wait.
- Run cfn-lint once on today's template and report it (DEPLOY.md says clean).
Ruling: land the `iac` job only with or after the guard file, so CI is not red on a missing file - cost if wrong: guard runs a few hours later.
Files: scripts/ci/iac_lint.py, scripts/ci/ci_local.py, Makefile, .github/workflows/ci.yml, tests/build/test_mvp_043_iac_lint_stage.py.
Proof: new file, tests/build, `python scripts/ci/iac_lint.py`.

## WS-01.11 (ready-with-addenda; code now, thresholds measured LAST)
Real dependencies: none open (01.4, 01.8 done). Measure after all other W4/W5 code is in and the machine is free.
Stale / traps:
- pytest.ini addopts still has the four --cov lines. No test depends on them (tools pass -o addopts=).
- services/{user-service,notification-service,analytics-service,orchestrator_service,personality_service} have no __init__.py, so coverage will not list their never-imported files and the total is too high. Add `include_namespace_packages = true` under [tool.coverage.report] and assert it in the test; check the report lists a never-imported file from one of them.
- src/solace_clinical exists: give it a floor (>= 80) now.
- A floor over a directory must be weighted: (covered_lines + covered_branches) / (num_statements + num_branches), falling back to percent_covered * num_statements when the report lacks the covered_* keys (the brief's test fixture has only those two).
- A floor path that matches no file in the report must FAIL (fail closed).
- tests/build/test_mvp_244_suite_runner.py pins build_command: add coverage flags only with --coverage.
- CI `coverage` job needs the uv sync line and the unit job's throwaway test secrets.
Rulings: the brief's "below 80 -> floor = measured" applies; record it as a W5 finding. A failing suite fails the coverage stage even if the threshold holds - cost if wrong: red CI for a known red.
Files: scripts/ci/coverage_gate.py, scripts/ci/run_suites.py, scripts/ci/ci_local.py, pytest.ini, pyproject.toml, .github/workflows/ci.yml, Makefile, tests/build/test_mvp_243_coverage_gate.py.
Proof: new file, test_mvp_038, test_mvp_244, one full `run_suites.py --tier unit --coverage <scratch>` plus the gate.

## WS-03.15 (blocked for the doc half; the env retirement can start now)
Real dependencies: docs that describe RS256-only (03.14, needs 07.10), backups (03.9, 03.16), confinement (03.13), alerts/Loki (04.12-14), pins (03.17 A). 03.11/03.12 wording too. 03.18 is not a real wait. Retirement (part A) waits only on W2/W3 being joined, and on 03.9/03.13/03.14 only as compose-file lane.
Part A, retire (retired: true, keep rows, remove from compose/ci). The scanner reports these legacy names unread today (28): CLINICIAN_REGISTRY_USER_SERVICE_URL, DIAGNOSIS_DB_PASSWORD, DIAGNOSIS_(SESSION_)REDIS_{HOST,PASSWORD,PORT}, ESCALATION_NOTIFICATION_SERVICE_URL, KAFKA_ENABLED, ORCHESTRATOR_TRUSTED_PROXY_HOPS, PERSONALITY_DB_PASSWORD, PERSONALITY_REDIS_{HOST,PASSWORD,PORT}, SAFETY_KAFKA_{BOOTSTRAP_SERVERS,ENABLED}, THERAPY_DB_PASSWORD, THERAPY_(SESSION_)REDIS_{HOST,PASSWORD,PORT}, USER_DB_PASSWORD, USER_REDIS_{HOST,PASSWORD,PORT}. Re-run the scan first. Keep TRUSTED_PROXY_HOPS (read by solace_security/rate_limit.py) and every MEMORY_* alias (still read).
Also: NOTIFICATION_USER_SERVICE_URL (hand-off 376): remove the AliasChoices entry in services/notification-service/src/domain/alert_settings.py:82, the compose line, and fix test_mvp_011_alert_settings. CONSUMER_KAFKA_{ENABLED,BOOTSTRAP_SERVERS} are still read by analytics config.py:103-104 -> keep (Ruling; cost if wrong: two dead compose lines). Keep bootstrap._warn_about_kafka_settings (Ruling: a leftover mock flag should stay loud). Remove LEGACY_RENDER_SOURCES (no compose file interpolates those two names) and its two uses in tests/deploy/conftest.py.
Pinned tests that break: tests/deploy/test_mvp_116_dev_db_password.py (reads USER_DB_PASSWORD), test_mvp_118_redis_auth.py (LEGACY), test_mvp_003_data_plane.py (LEGACY_DB_PASSWORDS), test_mvp_042_notification_env.py, test_mvp_225_cors_origins.py and tests/security/test_config_secrets_hardening.py (ORCHESTRATOR_TRUSTED_PROXY_HOPS), tests/bootstrap/test_mvp_332_w1_wiring.py, test_service_conformance.py, services/personality_service/tests/test_mvp_027_runtime_adoption.py. ci.yml lines 33, 115, 147 set KAFKA_ENABLED / USER_DB_PASSWORD. Move a property to the canonical name; never delete the assertion.
Part B corrections:
- README.md is the marketing page (no migration of its links survives: check every relative link).
- STAGING-BRINGUP.md is already mostly current (migrate job, SOPS, no 001->006). Still wrong: section 5's `for p in 8000 8001 ...` loop on /ready (the test forbids it; use `docker compose ps` / `exec`), section 2 "default is HS256", and it lacks LLM_PROVIDER=bedrock, BEDROCK_REGION, `aws bedrock list-foundation-models`, "AWS Artifact".
- X-02 (AWS BAA) is DONE (2026-11-02). Do not write "until the owner accepts the BAA"; write that the BAA is recorded and LLM_PHI_EGRESS_APPROVED stays false until the owner turns it on.
- KNOWN-LIMITATIONS: 1.6 already has the D-29 text. The required needle `CrisisResourcesLocaleFallback` names an alert that does NOT exist (only the counter solace_crisis_resources_fallback_total). Add the Prometheus rule first ([integrator] 04.12 adds it under this name) - never document an alert that is not there. 1.6 must also reflect what 07.12/08.21/11.21/14.22/15.23 really delivered (11.21 and 15.23 were `todo` in the tracker). Update 3.4, 3.5, 3.7, 4.2, 8.
- SYSTEM-DESIGN-SUMMARY.md still has both forbidden phrases (lines ~30-50); rewrite the table.
- Hand-offs addressed here: handoffs.md 67 (external monitors use /live; strict ENVIRONMENT exactly staging|production; CORS https only), 74, 81, 84, 224, 361, 362, 376, 463.
[integrator] Also: `docs/SYSTEM-DESIGN-SUMMARY.md:613-614` still list the PHQ-9 and GAD-7 routes (request R9 of WS-16); the note of `WEAVIATE_ENABLED` in the contract must say that strict refuses `true` (hand-off 990); limits to state: nobody is shown the stepped-care referral or `requires_clinical_review`, the pilot chat never ends a therapy or memory session, analytics counts no messages, MFA needs an operator when the phone is lost.
Rulings: docs state only what a file or test on the branch proves; an undelivered control is written as a limitation.
Files: the brief's list, plus docker-compose.observability.yml if touched, .github/workflows/ci.yml, alert_settings.py and the tests above.
Proof: tests/deploy, tests/build/test_mvp_038, tests/bootstrap, tests/security, notification and personality suites, render `--check` of .env.example, dev and strict boot smoke.

## Work no task owns
- The Prometheus rule `CrisisResourcesLocaleFallback` (WS-12 R-12-11) is in no rules file, WS-04 plan text or ledger hand-off. [integrator] Given to 04.12, under exactly this name.
- Real Trivy scan and cfn-guard run have no cloud path (X-14 class); first CI run of the PR is their evidence.

# Area: ops-alerts-release


Checked read-only against worktree `wt/w3final` (top `6d1abf2`, W3 tasks held). No test or container was run; claims about third-party images come from their tagged sources (tecnativa v0.3.0 haproxy.cfg, autoheal 1.2.0 entrypoint) and must be shown in RED. Every "Ruling" is a proposal until ledgered.

## All six
- Briefs give `D:\` commands, `checkpoint.ps1`, "No git commit" (D-17 superseded). Use CLAUDE.md commands. DOCKER = `SOLACE_REQUIRE_REALINFRA=1`.
- [integrator] Read `_order.md` first: it wins where it differs.
- Order: 04.12, 04.13, 04.14 one lane (same compose, rules, runbook). 05.18 after 05.17. 06.13 any time. 05.19 last to land.
- New third-party images (node-exporter, socket-proxy, autoheal, loki, alloy) are not on this VM (only prometheus v2.47.0, alertmanager v0.27.0). WS-03.17 (W4) pins third-party images by digest: whichever lands second pins them.

## WS-04.12 (ready-with-addenda; can start now)

**Stale or wrong**
- `AuditChainVerifyFailed` as written never sees "no good value": every audited service imports `audit_runtime` and exports `solace_audit_chain_verify_ok` as NaN, so `absent()` is never true. Use `min(solace_audit_chain_verify_ok) == 0 or absent_over_time((solace_audit_chain_verify_ok{service="user-service"} == 1)[26h:5m])`, `for: 30m` (handoffs:583). NaN is not `== 0`. user-service already checks at start and daily (in-process gauge), so this works without the nightly job.
- `BackupStale` with one `for: 30m` cannot meet 05.18's "rule window plus 120 s". Use `(time() - max(solace_backup_last_success_timestamp_seconds{store="postgres_base"}) > 93600) or absent_over_time(solace_backup_last_success_timestamp_seconds{store="postgres_base"}[30m])`, `for: 5m`.
- "Annotations may template only service, group, topic, channel" is pinned by `test_annotations_template_only_infrastructure_labels`. HostDiskUsage needs `mountpoint`: add it to the allowed set.
- [integrator] **Dev has no backup agent** (05.17, ruling 1: the fragment joins strict only), so `BackupStale` and `WalArchiveStale` fire in every dev stack for ever. Do not silence them; say it in the runbook, and let no dev test wait for "no alert at all".
- Counter rules follow a pinned pattern (two arms, `keep_firing_for: 1h`, a twin with `failing: now`): `AuditWriteFailures` must too. Then add it to `COUNTER_ALERTS` in `test_mvp_036_alert_rules.py`, and its runbook section needs what `test_the_runbook_of_a_held_alert...` asks ("in the last hour" meaning, step 1 with `ALERTS{alertname=...,failing="now"}` and "[Is it still happening]").
- Every new alert needs a `## <alertname lowercase>` section in `alerting.md` and a firing and a silent promtool case.

**Add (open hand-offs)**
- `AuditVerifyTextfileStale`: `time() - node_textfile_mtime_seconds{file=~".*solace_audit[.]prom"} > 93600` (588). Silent while no file exists. No alert on a falling tip_seq (588 replaces 583 on that).
- [integrator] **The alert is called `CrisisResourcesLocaleFallback`** (plan R-12-11, R-12-12, and the test of WS-03.15 looks for that name), on `solace_crisis_resources_fallback_total` (951): counter pattern, `sum by (service, reason)` with `reason` added to the allowed annotation labels only if you show it, severity **warning**, not `path: crisis` (the fallback text is shown and nobody is unpaged; the operator learns that a user from outside the US reached the crisis path, D-31). Until WS-11.21 and 15.23 land the counter stays at 0.
- Runbook CrisisEventPublishFailures: add the database-down text of 915.
- Tick 1028/1031 with a note (start and daily check, gauge alerted here).

**Files:** brief's list, plus `tests/bootstrap/test_mvp_036_alert_rules.py`. `tests/bootstrap/test_mvp_036_prometheus_scrape.py` stays green (check its job-name assertion).

**Dependencies:** 04.11 and 03.9 are not code dependencies: agree the metric and volume name `solace_textfile_metrics`; promtool uses synthetic series. [integrator] Build now, **land after 03.9+03.16**: before that a mail about a missing backup goes out from every strict stack. Real: WS-09.12 (held in the W3 stack) for the gauge. Until 03.9 runs, BackupStale fires in every stack: correct, do not silence.
**Waits:** CR-13 (nightly verify timer on the AWS host, `--textfile`, `--expect-tip`, user-service volume mount and writability; handoffs 582-590) does not belong here. [integrator] The host timer is WS-03.11, the `/textfile` mount of the strict user-service is WS-03.13. The command there is `exec -T user-service /app/docker/entrypoint.sh python -m solace_security.audit_runtime verify`.

**Rulings**
1. node-exporter runs as `user: "65533:65533"`: its default 65534 is alertmanager's secret-reader uid (`SECRET_READER_UIDS`) and `/:/host` would show it that 0400 file. Exclude `/host/run` if the builder can read any secret there (prove with `exec ... cat`). Cost if wrong: one line.
2. Not tuned for pilot: thresholds as listed.

**Traps:** `rslave` can be refused by some hosts ("not a shared or slave mount"): prove `up`. Textfiles must be world-readable.
**Proof:** `tests/bootstrap`, `tests/deploy`, `tests/solace_events/test_mvp_353_event_metrics.py`, `tests/solace_testing/test_mvp_039_w1_alerting_suite.py` (read the rules file); promtool DOCKER.

## WS-04.13 (ready-with-addenda; the brief's design does not work as written)

**Wrong, must change**
1. `POST=0` denies every POST first (`http-request deny unless METH_GET || { env(POST) -m bool }`), so restart is refused. `POST=1` with `CONTAINERS=1` allows create and exec: host takeover. The env switches cannot express restart-only. `CONTAINERS=1` GET also allows `/containers/{id}/archive` (reads secret files).
2. autoheal 1.2.0 treats `tcp://` as HTTPS with client certs in `/certs`; `tcp://docker-socket-proxy:2375` cannot work.

**Ruling (fail closed; cost if wrong: one config file):** keep the pinned proxy image, mount our own `infrastructure/docker-socket-proxy/haproxy.cfg:/usr/local/etc/haproxy/haproxy.cfg:ro`, default deny, two frontends:
- unix socket on a shared volume (`bind /sock/proxy.sock mode 660`), for autoheal: `GET /containers/json`, `GET /containers/{id}/json`, `POST /containers/{id}/restart` only. autoheal `DOCKER_SOCK=/sock/proxy.sock`, `network_mode: none`, volume `docker_proxy_sock:/sock`.
- tcp 2375 on `socketproxy` (`internal: true`), for Alloy (04.14): GET only, `/_ping`, `/version`, `/containers/json`, `/containers/{id}/json`, `/containers/{id}/logs`, `/networks`. No restart.
Anchor every path regex with `$` (optional `/v[0-9.]+` prefix). Do not use stop/kill/exec/archive. Drop the env switches.

**Stale in the tests**
- Brief's pins change: `DOCKER_SOCK`, `ALLOW_RESTARTS/POST/EXEC`. Assert the haproxy.cfg allow lines instead, plus a realinfra test: restart 204-class, `create`, `exec`, `stop`, `archive` 403. The volume entry must not contain the text `docker.sock` outside the proxy (`/sock/proxy.sock` is fine).
- e2e: `docker restart` by the API does not raise `RestartCount` (only the restart policy does). Compare `.State.StartedAt`, else the test can never pass.

**Files:** brief's, plus the haproxy.cfg.
[integrator] **Also harden `alertmanager` here** (WS-03.13 leaves it to WS-04): the same anchor written out in this fragment, `read_only: true`, the capabilities that its secret-reading start script needs and no more; add it to the table of `tests/deploy/test_mvp_354_confinement.py`. The same for node-exporter (04.12), loki and alloy (04.14).
**Dependencies:** WS-03.13 (labels `solace.autoheal`, W4, not built) is real for the e2e restart; bootstrap test, rule, promtool can be built now. 04.12 shares files only.

**Traps**
- The observability fragment is in both E2E profiles: once labels exist autoheal restarts unhealthy containers during fault tests. `grep -rn 'fault.pause\|fault.stop' tests/e2e` and re-run `test_w1_crisis_faults.py`. A stopped container is not restarted.
- autoheal's label filter covers every compose project on the host (parallel E2E lanes; the gate beside staging on one host). Note it in the runbook.
- A paused or hung container cannot be scraped, so `ContainerUnhealthy` fires only after the restart (changed `process_start_time_seconds`).
- `read_only`: proxy needs tmpfs `/run`; verify which user the image runs as (needs to open the real socket with `cap_drop: ALL`).
- `ContainerUnhealthy` annotation templates `service` only; runbook section: deploys fire it once.

**Proof:** `tests/bootstrap`, `tests/deploy`, promtool, boot smoke dev and strict, the e2e file (full stack).

## WS-04.14 (ready-with-addenda; after 04.13)

**Stale or missing**
- Alloy `discovery.docker` also lists networks; the brief's `NETWORKS=0` breaks it (covered by the 04.13 config above).
- `e2e_stack.urls` are in-network URLs; `urls["loki"]` does not exist. Publish loki on an ephemeral 127.0.0.1 port in a new test fragment `infrastructure/test/compose/loki-e2e.yml`, add it to `StackConfig.compose_files` and `_build_stack` in `src/solace_testing/e2e.py`. `tests/solace_testing/test_mvp_039_e2e_helpers.py` (about lines 199-221) pins the file list: update.
- Project filter: pass `SOLACE_COMPOSE_PROJECT: ${COMPOSE_PROJECT_NAME}` to alloy and keep on that label.
- Loki `-verify-config` needs a full `schema_config` (tsdb), `path_prefix`, `delete_request_store` with retention. Alloy needs a volume for positions.

**Add: log alerts (no other owner; Loki ruler to `alertmanager:9093`, rules in `infrastructure/grafana/loki/rules/`, mounted under the single tenant `fake`)**
- page, path crisis, any occurrence: `safety_crisis_record_lost`, `safety_crisis_record_retry_full`, `orchestrator_crisis_publish_retry_abandoned`, `crisis_screen_failed`, `chat_refused_message_not_screened`, `chat_refused_messages_left_at_stop`, `user_pii_unreadable`, `care_team_patient_unreadable` (handoffs 613, 680, 693, 771, 800; grep each name in code first).
- page: `erased_account_sessions_not_revoked` (903); `consent_claim_unavailable` more than 5 in 10 min (1081).
- Also scrape loki and alloy and add `LogPipelineDown`, or these alerts fail in silence.
- Annotations carry no log line and no user id. Each gets a runbook section.

**Rulings** (fail closed for privacy): ship only the nine app services, `migrate`, `alertmanager` (allow-list on the service label); not postgres, kafka or caddy (statement text, query strings with one-time tokens). No published Loki port outside the test fragment. Labels `service`, `container` only. Cost if wrong: a longer allow-list later.
Test addition: assert no `ports` on loki in the product fragment.

**Files:** brief's, plus prometheus.yml, rules/solace.yml and its promtool file (LogPipelineDown), loki rules, test fragment, e2e.py and its test.
**Dependencies:** 04.13 (proxy) real.
**Proof:** `tests/bootstrap`, `tests/deploy`, `tests/solace_testing`, Loki `-verify-config`, the e2e recreate test (full stack), boot smoke.

## WS-05.18 (ready-with-addenda; after 05.17)

**Checked:** no MFA, forgot or reset route exists (`/auth/reauth` does); HS256 user tokens are accepted unless `AUTH_ALGORITHM=RS256`; no per-service keys. Paths: `POST /api/v1/auth/mfa/enroll/start`, `/enroll/confirm`, `/mfa/verify`, `/api/v1/auth/password/forgot`, `/password/reset`.

**Corrections**
- `crisis_path_alert` (ServiceNotReady after stopping notification) passes today: no manifest entry for it (strict XPASS). Use `wait_alert_quiet` first, pass `service="notification-service"`, start the service again in `finally`.
- ContainerUnhealthy: `fault.pause` cannot make it fire (no scrape, no restart is certain). Send SIGSTOP (`docker compose kill -s SIGSTOP <svc>`) and let autoheal restart it; restore in `finally`.
- BackupStale: the hook is WS-03.16 `run --rm backup age-metric <seconds>` (W4). The command does not exist yet, so the hop fails there; timeout = rule `for` (5m) + 120 s.
- [integrator] **No manifest entries reach the branch.** Write the cases right after 05.17 in its worktree, take the RED once on that strict stack with `SOLACE_MANIFEST_IGNORE=1`, hold the patch, and land it green as the last task of W4. Otherwise eight other tasks each edit the manifest and each need a strict run to do it. Only if W4 must close without one of them: one entry per case with `expected_failing_hop`, anchored `cause`, `target_wave: 4`, `profiles: [strict]`.
- `mint_service_token_with_key` reads `SERVICE_TOKEN_PRIVATE_KEY_PEM.<service>` from the run secrets (generator gets them from WS-03.14); absent key must raise a clear error inside the hop (that is today's cause). Never print keys or tokens (`_Secret`).
- After WS-08.16 a clinician without a factor gets a challenge or refusal at login, and `provision_clinician` (used by every crisis suite) logs in. [integrator] That harness change is a commit of its own, **05.18a**, made in the 08.16+08.17 lane and landed with it: `totp_now`, `login() -> dict`, `mfa_verify`, and `provision_clinician` enrolls and verifies when login asks (a clinician account must also keep its secret and its last used time step, because a code works once). 05.18 only uses it; it must not wait in 05.18, which comes last.

**Files:** as brief, plus `tests/solace_testing` helper tests. pyotp is in `requirements.in`; check `requirements-dev.lock`.
**Dependencies:** 05.17 (creates `test_w4_enterprise.py`). [integrator] Not 05.16 as a whole, see 05.17. Nothing else to write it red; 04.12, 04.13, 03.14, 03.16, 07.10, 07.11, 08.15-08.19 turn it green, each removing its own entry.
**Traps:** the reset link goes to the fake mailbox; rate limits on login (helpers already wait on 429).
**Proof:** `tests/solace_testing`; the file strict with `SOLACE_MANIFEST_IGNORE=1` (red), then without (XFAIL); all `tests/e2e`.

## WS-05.19 (ready-with-addenda; split: build now, AWS part waits for X-01)

**Stale or wrong**
- D-17 superseded: the gate runs from a commit. `archive_command(rev)` = `["git","-C",<repo root from __file__>,"-c","core.autocrlf=false","-c","core.eol=lf","archive","--format=zip","-o",<out>/<rev>.zip, rev]` (DEPLOY.md 0.5/section 4). No `D:\Repo` or `D:\tmp` literals; the test and the ps1 pins change (`-Python` parameter, default `.venv\Scripts\python.exe`).
- Keep DEPLOY.md's integrity step: `remote` computes sha256 of the zip and `host_commands` verifies it (`sha256sum -c`) before unpack (bucket writable by the deployer key). Add a test.
- `host_commands`: check `/opt/solace-staging-ready` first; call `/usr/local/bin/uv`; SSM output under `gate/<rev>/ssm-output/`; bucket objects expire after 14 days (handoffs 559).
- Preflight failure text names two policies (`SolaceStagingDeployerForMedCodexLocal`, `SolaceStagingRolesForMedCodexLocal`) plus boundary (562). `iam:SimulatePrincipalPolicy` is not in the deployer policy; DEPLOY.md says the user's IAM read access has it. Keep, fail closed.
- `plan()` takes suites from `scripts/ci/suites.py` `SUITES` (contracts and clinical already in it: no duplicates), then `tests/realinfra` one process per subdirectory (13; handoffs 709), `tests/migrations`, `tests/build`, then `tests/e2e`. Assert that set, not the brief's literal list.
- `build_images.py --all --tag --context --probe` exists; boto3 1.40.61 in both locks; stack outputs `InstanceId`, `ArtifactBucketName` exist.
- `scripts/test/release_gate.py` imports as `scripts.test.release_gate` (`__init__.py` exists).

**Split**
- Now, no AWS: release_gate.py, ps1, PRR.md, the unit tests with stubs.
- Land last: `test_no_expected_failures_or_shortcuts_remain` (covers `tests/e2e`, `tests/e2e/phrase_recall`, `tests/contracts`) stays red until every owner removed its entry; this task does not delete entries whose journey still fails.
- Waits (AWS, X-01/X-07): preflight against the account, `remote`, the gate run, "Gate runs" and restore-drill S3 evidence in PRR. Controller/owner machine only.

**Rulings:** PRR items for X-04/X-15 sign-off carry `Ruling:` with the owner's 2026-12-23 decision (after the controlled launch); X-05 on-call stays unchecked and blocks go-live: give it a `Ruling:` line saying "blocks go-live", never tick it. PRR also lists an external watcher for Prometheus, Alertmanager and the mail relay (handoffs 296, 945). No skip of a red suite in `run`.
**Traps:** the CLAUDE.md known-red `test_no_events_emitted_without_publisher` (WS-12.6) and TLS cases would fail the gate: must be green by then. Host disk and memory for two full runs; autoheal and ports beside a running staging stack.
**Dependencies:** to land: 05.18 and all of W4/W5. To build: nothing.
**Proof:** `tests/e2e/test_release_gate.py`, `tests/scripts`, `tests/deploy`; Docker rehearsal last (labelled REHEARSAL).

## WS-06.13 (ready-with-addenda; can start now)

**Stale:** `OffsetTracker` (`src/solace_events/consumer.py:149`) is no longer used by the consumer; only exported (`__init__.py`) and tested (handoffs 163: "prune it or retire it").
**Ruling:** prune, do not delete (owner: no unneeded deletions). Cost if wrong: dead code stays.
**Implement:** prune in BOTH exits of `mark_processed`: when `pending` is empty set `processed[key]=set()`, `_min_offset[key]=committable`; in the contiguous walk drop offsets `< cursor` and set `_min_offset=cursor` only when it advances. The brief's two tests are consistent with the code (add `@pytest.mark.asyncio` if the suite's mode needs it).
**Traps:** a redelivered offset below the pruned point lowers `_min_offset`; it must never raise a commit above an unprocessed offset (add that case).
**MVP-267 closure:** all three files exist: `tests/realinfra/event-plane/test_mvp_132_outbox_same_transaction.py`, `tests/realinfra/safety-detection-lexicon/test_mvp_081_088_escalation_outbox_txn.py` (WS-12), `tests/realinfra/accounts-roster-consent-erasure/test_mvp_034_registration_schema.py` (WS-14). This part needs Docker (brief says no real infra).
**Files:** consumer.py, new test. `tests/solace_events/test_consumer.py::TestOffsetTracker` stays green.
**Dependencies:** 06.4 (in). **Proof:** `tests/solace_events`; the three realinfra files.

## Hand-offs with no task here
- 296/945 external dead-man switch: needs a service outside the host; before go-live (PRR line).
- 98, 219, 289, 293, 346: W1/W2 items on alert metrics, look done in the rules (CrisisMetricMissing); controller to tick after check.

# Area: identity-mfa


Checked on 2026-12-24 by reading `scratchpad/wt/w3final` (`6d1abf2`), the lane `ws0814`, briefs, plan, hand-offs. No test was run. Read a section after its brief: where it corrects the brief it wins; a ledgered Ruling wins over both. Every "Ruling" is a proposal until the controller ledgers it.

## Order and shared files

| Step | Task | Real wait | Only a shared lane |
|---|---|---|---|
| 1 | 08.15 | none, start now | `tests/migrations/test_chain_real_pg.py` |
| 1 | 07.11 (build) | [integrator] two commits: (a) `require_mfa_for_roles`, `has_role_with_mfa` and the two markers in `middleware.py`, which nothing calls yet: **lands at any time**; (b) the MFA rule in `can_access_subject` and the four services: **lands after step 2**. 16.14 and 15.15 (W3): whichever lands second adds `mfa=True` to the clinician cases | `middleware.py` |
| 1 | 07.10 (build) | none in code; [integrator] **lands after or with 03.14**; 08.19 follows in the same worktree | `auth.py`, `runtime/bootstrap.py` |
| 2 | 08.16+08.17, one run, two commits, **one landing** | 08.14 (W3, being built), 08.15, the harness commit 05.18a ([integrator] made in this lane) | not 07.11, although the plan says so |
| 3 | 13.16, 14.21 | 07.11 ([integrator] part (a) to build) | 14.21 shares the user-service suite |
| 3 | 08.18 | 08.14, 08.15 | 08.17 is lane only |
| 4 | 08.20 | 08.14 | 08.18 (validator), 08.19 lane only |
| 4 | 08.19 | 07.10 | 08.18 lane only (`identity_wiring.py`) |
| 5 | 07.9 | 16.12, 18.8, 15.11 (W2; [integrator] 15.11 takes the guard of therapy `/status`), 13.16, 14.21, 07.11 | - |

- **Why 08.16 and 08.17 land together:** after 08.16 alone a clinician or admin gets an enrollment token and no route takes it, so no staff member can sign in.
- **Why 07.11 lands after them:** before, no token has `mfa=true`, so every clinician route would be 403 on a running stack.
- [integrator] **Checked in the code:** 03.14 may land alone. With `AUTH_ALGORITHM=RS256` and the legacy flag off, `_decode_claims` still takes an HS256 *service* token (`auth.py:634-640`) and user-service signs RS256 as soon as its key is there. 07.10 needs 03.14 on a strict stack. 07.10 does not need 08.19: `start_service_tokens` already refuses the start. 08.19 needs 07.10. So: 03.14, then 07.10 and 08.19, or all three at once.
- **Why 07.10 lands with 03.14:** compose and `env-contract.yaml` set strict to HS256 with the legacy flag `true`. 07.10 refuses both, so every strict stack stops booting until 03.14 changes them.
- User-service lane (one suite; `api_auth.py`, `identity_wiring.py`, `main.py`, `identity_testkit.py`, `docs/api/auth.md`): 08.14, 08.16+08.17, 08.18, 08.19, 08.20, 14.21.
- **AWS:** none of the eleven needs it. Later: real reset mail through SES (X-03), real keys in the SOPS file (X-07).

## Rules for every task here

- Commands: `export PYTHONPATH="$PWD:$PWD/src" ENVIRONMENT=test TELEMETRY_ENABLED=false`; `.venv/bin/python -m pytest <path> -o "addopts=" -p no:logging -q`; real infra adds `SOLACE_REQUIRE_REALINFRA=1`. `D:\...` and `checkpoint.ps1` in the briefs are stale.
- **`UserRepository.update(user)` does not exist**, and `test_ws14_f2_column_updates.py` forbids a repository method that takes a `User`, any call of `update` on a user repository, and an `UPDATE ... users` outside `postgres_repository.py`. Tests set up with `state.user_repository.overwrite(user)`; `get_by_id` returns a copy.
- **Real-infra tests in `tests/realinfra/identity-auth-mfa` never import from `src`** (hand-off 714; the briefs' files do, and fail at collection). Re-export each new class in `identity_testkit.py` with `# noqa: F401` and import it from there.
- Strict: `_is_strict(runtime.spec.environment)` in `identity_wiring.py`, `in_strict_environment()` in routes. Never the bare `is_strict_environment()`.
- Each new attribute of `app.state.service` gets a None default in `ServiceState` (`services/user-service/src/main.py`) and one in the kit. A missing or failing store is 503 `IDENTITY_BACKEND_UNAVAILABLE`, never a sign-in.
- Mint only with `src.auth.issue_token_pair(...)` after the session exists, with `not_after=session_manager.ends_at(session)`. It adds `cns` and `loc`; the brief's `loc=locale_claim_for(user)` needs no code of its own.
- One use of a token = `rotation_store.consume(jti, expires_at=..., child_jti=str(uuid4()))`; go on only when `kind == "rotate"`. "Blacklist the jti" is two steps and lets two parallel requests through.
- Routes that return a token or code: `dependencies=[Depends(no_store)]`.
- Audit with 08.14's `audit_auth_event(event_type, *, outcome, action, user_id, reason_code, session_id, amr, mfa, ...)`. `AUTH_MFA_FAILED`, `AUTH_MFA_ENROLLED`, `AUTH_PASSWORD_RESET` exist.
- `test_mvp_217_auth_contract_doc.py`: every new route needs a heading ``### `POST /api/v1/...` `` in `docs/api/auth.md` with its success status in backticks and `Limit: N a minute`. Its list of modules whose error codes must be documented is `api_auth.py`, `api_deps.py`: add `mfa.py` and `password_reset.py`.
- Limits exist already (`rate_limit.py`): `auth-mfa` 10, `auth-forgot` 5, `auth-reset` 10, `auth-password-change` 5.
- Log ids and `error_type` only: no code, secret, token, hash or address.

## WS-08.15 (ready-with-addenda; can start now)

**Stale in the brief**
- `test_mvp_041_user_scoped_data_is_rls_protected_at_head` fails on `password_reset_tokens`: a `user_id` table without RLS must be in `RLS_DEFERRED` (`tests/migrations/test_chain_real_pg.py:235`). Add it with the reason "slot 013 (WS-08.15): looked up by token hash before authentication, so no user context".
- 009's predicate is a constant to copy, not to import: `user_id = NULLIF(current_setting('app.current_user_id', true), '')::uuid` (as `014_safety.py:41`).
- `gen_random_uuid` default is not asked for `mfa_recovery_codes.id`: the INSERT passes the id.

**Files:** `migrations/versions/013_identity_mfa.py`, `tests/migrations/test_chain_real_pg.py`, new `tests/realinfra/identity-auth-mfa/test_mvp_344_slot_013_schema.py`.
**Dependencies:** 02.3, 05.2, `insert_minimal_user` (all in). 08.14 is only the barrier.
**Rulings**
1. Keep the plan's own table `password_reset_tokens`, although slot 012's `account_tokens` has the same shape - the briefs of 08.18 and this one test it by name - cost if wrong: one table too many.

**Traps:** `op.execute` for ENABLE, FORCE and the two policies; downgrade drops policies first; keep the slot's docstring (a test reads it). A database already at head does not get the new tables: recreate dev and test databases after landing. `solace_app` gets DML from 009's default privileges; revoke nothing.
**Hand-offs:** none.
**Proof:** new file, `tests/migrations` (Docker), `tests/realinfra/identity-auth-mfa` in its own process.

## WS-08.16 (ready-with-addenda; one run and one landing with 08.17)

**Stale in the brief**
- "`verify_token` decodes them only with a matching `expected_type`" does not work as written: `verify_token` needs `email` and `role`. Copy the reauth pattern (`jwt_service.py:447-532`): `create_step_up_token(user_id, token_type, amr, password_hash)` and a new `verify_step_up_token(token, *, token_type) -> StepUpClaim(jti, user_id, amr, expires_at, password_mark)`. Claims: `sub, type, amr, pwm, jti, iat, nbf, exp, iss, aud`; no email, role or roles. **Check that the header's alg equals `config.algorithm`**, as reauth does, or a holder of the shared HS256 secret can mint one while legacy tokens are accepted.
- `login` is no longer "password gate, then tokens": put the step-up **after** `record_login_attempt(success=True)` and **before** `create_session` (`api_auth.py`, about line 625). In `oauth.py` the one place is the start of `_sign_in` (it serves `/exchange` and `/link`).
- `response_model=TokenResponse` drops the challenge: use a union of `TokenResponse` and two small models on `/auth/login`, `/exchange` and `/link`.
- `client_ip(request)` is `api_deps.request_ip(request)`.
- `FailureCounter` is not on the state: `SessionSecurity` holds only the guard. Add `failure_counter` there and to `ServiceState` (the kit has it already).
- `api_deps.require_mfa_for_roles` has no caller: the admin routes use the shared middleware, and 14.21 names the shared function. See ruling 5.

**Files:** the brief's, plus `services/user-service/src/main.py`, `services/user-service/src/auth.py` (only if the sign-in end moves there), `services/user-service/tests/test_mvp_217_auth_contract_doc.py`, `docs/runbooks/clinician-onboarding.md` (line 99: enrollment at first login), and for the landing `src/solace_testing/e2e.py` (`_login`, `provision_clinician`; owner 05.18). No existing user-service test logs a clinician or admin in, so none breaks there.

**Dependencies:** 08.14 (audit helper and final call sites), 08.15 only for 08.17's store. Not 07.11: nothing here calls it.

**Rulings**
1. **Count before checking.** `failure_counter.incr("mfa_attempts:<jti>", 300)` first; over 5 is 401 `MFA_TOKEN_INVALID` without looking at the code; then check; on success clear, then consume the token. Counting after a wrong code lets parallel guesses pass five - cost if wrong: one request order.
2. **A second counter per account**, `mfa_fail:<user_id>`, 10 attempts in 15 minutes, cleared on success; above it 429 `MFA_LOCKED` with `Retry-After`. Whoever has the password gets a new token at each login, so a limit per token alone allows endless guessing - cost if wrong: the owner waits 15 minutes while somebody with their password guesses; the acknowledgement link still works.
3. **The token dies with the password.** Claim `pwm` = first 16 hex of `sha256(password_hash)`; `/mfa/verify` re-reads the account and refuses with `MFA_TOKEN_INVALID` when it is gone, cannot log in or has another hash. Otherwise a token taken before a reset is still good after it.
4. A failing factor lookup is 503 before any session or token. Never "no factor".
5. Do not build a second `require_mfa_for_roles` in `api_deps`; drop its test (07.11 and 14.21 cover it) - nobody would call it - cost if wrong: ten lines.
6. `/link` stores the link and then asks for the second factor - the password proved the account - cost if wrong: a link to the same address that still needs the factor.
7. The step-up answer writes no `AUTH_LOGIN_SUCCEEDED` and no `logins` count; both come from `/mfa/verify`, with `amr=(<first>, "otp")`, `mfa=True`.
8. A refresh keeps `mfa` from its token. A staff session from before W4 keeps `mfa=false`, gets 403 on staff routes and must sign in again - right, nothing to do.

**Traps**
- `hmac.compare_digest` raises on non-ASCII text: `code` is `^[0-9]{6}$` in the request model, `recovery_code` at most 32 characters; exactly one of the two, else 422.
- `matching_step` compares all three steps and returns the step, not a bool; `advance_last_used_step` decides.
- `hash_recovery_code`: lower case, drop `-` and spaces, then sha256.
- `mfa.py` must not import `api_auth` or `oauth` at module level (they import it): import `_sign_in` inside the handler, as `google_oauth_link` does. Give `_sign_in` an `mfa: bool = False` parameter and skip the step-up when it is True.
- Strict must not run on `InMemoryMFARepository`; this is the second reason for one landing with 08.17.
- The shared validators already refuse `mfa` and `mfa_enroll` tokens (unknown type). Add one test; do not add the types to `solace_security.auth.TokenType`.

**Hand-offs:** 1076 and 1079 (mint helper), 789 (`not_after`).
**Proof:** new file; add tests for: parallel guesses, the account limit, a password changed between login and verify, a failed lookup, `/exchange` and `/link` challenges. Then the user-service suite, `tests/bootstrap -k user-service`.

## WS-08.17 (ready-with-addenda; second commit of the 08.16 run)

**Stale in the brief**
- `/auth/reauth` already has the `code` field; `api_auth.py` answers `MFA_NOT_ENROLLED` for every code. Keep that for users without a factor: `test_mvp_229_a_second_factor_code_is_refused_until_mfa_exists` pins it.
- `confirm_factor` plus `add_recovery_codes` in one transaction cannot be done from the service layer. Make it one repository method: `confirm_factor(user_id, step, recovery_hashes) -> bool`; the in-memory one takes the same arguments.
- The real-infra file imports `src...` (see the rules): add `PostgresMFARepository`, `MFAService` to the kit's re-exports.
- **Erasure (R-10) has no other owner.** Registered here, or the encrypted secrets survive a deletion.

**Files:** the brief's, plus `services/user-service/src/main.py` (pass the repository to `UserService`), `src/domain/service.py`, `src/domain/erasure.py`, `src/infrastructure/postgres_repository.py` (`LATE_ROWS_SQL`), `tests/identity_testkit.py`, `tests/test_mvp_107_runtime_adoption.py` (store names), `tests/realinfra/accounts-roster-consent-erasure/test_mvp_029_erasure_fanout_pg.py` (one case with a factor).

**Dependencies:** 08.16; `get_phi_codec` (09.7) and `acting_as_user` are in. `codec.encrypt(value, *, field, owner_id)`, `active_key_id`, prefix `enc:v1:` are as the brief says.

**Rulings**
1. **Erase the factor in the transaction that ends the account**, like `LinksErasedWithAccount`: the store `identity_mfa` reports 0 before, and `LATE_ROWS_SQL["identity_mfa"]` is one statement: `WITH codes AS (DELETE FROM public.mfa_recovery_codes WHERE user_id = $1) DELETE FROM public.user_mfa_factors WHERE user_id = $1`. Deleting earlier would leave a staff account without its factor when the erasure fails. In development without that transaction delete it next to `_delete_account_links`.
2. **Enrolling with an access token needs a fresh proof:** the session is at most 300 s old, or `X-Reauth-Token` with purpose `sensitive` is verified and consumed; else 401 `REAUTH_REQUIRED`. Otherwise a stolen access token can put the thief's factor on the account and shut the owner out. The brief's tests log in just before and stay green - cost if wrong: one more password prompt.
3. **Reauth for an enrolled user takes only a code.** Password alone or a fresh Google sign-in alone is 400 `MFA_CODE_REQUIRED` and is not counted; a wrong code counts in `StepUpGuard` (hand-off 897). A recovery code is accepted in `code` too: a user without their phone must be able to delete the account.
4. `confirm` counts attempts like `/mfa/verify` (`mfa_enroll_attempts:<jti or sid>`, 5), and an enrollment token is consumed on success.
5. `upsert_pending_factor` never touches a confirmed row: `ON CONFLICT (user_id) DO UPDATE ... WHERE user_mfa_factors.confirmed_at IS NULL`, and the INSERT reads the live account (`SELECT ... FROM public.users WHERE id = $1 AND deleted_at IS NULL FOR SHARE`), as every insert of user rows here does. No row written is `MFAAlreadyEnrolled` or account gone.

**Traps**
- Lookups run without a request user: every method inside `acting_as_user(user_id)`, or RLS shows no factor and **login would go on without MFA**. Prove this case on real Postgres.
- An undecryptable secret (`PHIDecryptError`) is 503, not "wrong code" and not "no factor".
- The audit detail `stores` allows 128 characters; with `identity_mfa` and 08.18's `identity_reset_tokens` it is 116. Use exactly these two names (hand-offs 1026, 1029).
- The code used at login cannot be used again for reauth in the same 30 s: say so in `docs/api/auth.md`.
- otpauth URI: `pyotp.TOTP(secret).provisioning_uri(name=account_label, issuer_name="Solace-AI")`; never log it.

**Hand-offs:** 897, 1026/1029 (part), 1079.
**Proof:** both new files, user-service suite, real infra `identity-auth-mfa` and `accounts-roster-consent-erasure` (two processes), then at landing one dev stack: provision, enroll, log in with a code, acknowledge an alert.

## WS-08.18 (ready-with-addenda)

**Stale in the brief**
- `User.set_password_hash` + `user_repository.update(user)` is impossible (rules above). Instead a new `UserRepository.reset_password(user_id, new_hash, *, conn=None) -> bool` in `repository.py`, `postgres_repository.py` and `tests/fixtures.py`: one UPDATE that sets the hash, `login_attempts = 0`, `locked_until = NULL`, `email_verified = true`, `email_verification_token = NULL`, `status` pending to active by CASE (as `MARK_EMAIL_VERIFIED_SQL`), `WHERE id AND deleted_at IS NULL`. **Leave `domain/entities.py` alone.**
- `redeem` and then a separate password write uses the token up when the write fails. Follow `PostgresAccountTokenRepository.complete_account_setup`: `store.complete_reset(token_hash, new_hash, user_repository=...) -> UUID | None`, one transaction, account row locked first. Keep `redeem` for the brief's concurrency test.
- `start_identity` runs **before** the user repository exists (`main.build_user_service_state`). Build only the store there; build `PasswordResetService` in `main.py` after the repositories.
- `PasswordResetMailer`: `UserService._send_account_email` (`domain/service.py:1147`) is the pattern (timeout from settings, `frontend_url.rstrip("/")`, `urlencode`). The brief's test patches `password_reset.service_auth_headers`, so keep the class.
- `RegisterRequest` and `PasswordChangeRequest` hold the same rules twice; both use the new `validate_password_strength`.

**Files:** the brief's without `entities.py`, plus `services/user-service/src/main.py`, `src/infrastructure/repository.py`, `src/infrastructure/postgres_repository.py`, `src/domain/erasure.py`, `src/domain/service.py`, `tests/fixtures.py`, `tests/test_mvp_217_auth_contract_doc.py`, `tests/test_mvp_107_runtime_adoption.py`, `tests/realinfra/accounts-roster-consent-erasure/test_mvp_029_erasure_fanout_pg.py`.

**Dependencies:** 08.14, 08.15. In already: 14.6, 07.3, 13.12, 13.7 (template pinned by `test_ws08_password_reset_template_keeps_its_contract`), `service:write:notification` for user-service. 08.17 is lane only.

**Rulings**
1. A reset never removes or skips the second factor: the next login still asks for it.
2. Hash the new password before touching the token, so a failure there leaves the link good.
3. The password is stored, then `revoke_all(user_id, reason="password_reset")`. If that fails: 503 with the text of `change_password` ("Your password was changed, but your devices could not be logged out"). The link is used up; a second reset ends the sessions.
4. In the same transaction mark the user's other reset tokens and unused `account_setup` tokens used: an old setup link must not set a password after a reset.
5. Store `identity_reset_tokens` is erased with the others and has a line in `LATE_ROWS_SQL`; `issue` inserts from the live account `FOR SHARE`.
6. Throttle with `_resend_email_allowed("password-reset:" + address)`, 3 an hour per process, as the two existing budgets. Over it: still 202.

**Traps:** look the address up with `_login_address` (provisioned accounts can have one that registration refuses). Lookup, issue and mail run in `BackgroundTasks` and raise nothing. An unknown, a used and an expired token have the same 400. A suspended account keeps its status. No link in a log line, also not on a mail error.
**Hand-offs:** 1026/1029 (second half). It also closes the known gap "an address registered first by a stranger blocks Google sign-in": the owner resets, then links.
**Proof:** both new files plus: a failed write keeps the token usable (Postgres), a reset with a confirmed factor still gets the challenge; user-service suite; both real-infra directories. **Waits for AWS:** nothing but real mail delivery.

## WS-07.10 (ready-with-addenda; build now, [integrator] land after or with 03.14)

**Stale in the brief**
- The verifier is now `_decode_claims` (`auth.py`, 07.5), which `decode_token_sync` and `decode_token_async` share. Change it there, or the async path (every request) stays open.
- **`AuthSettings` sees only the bare `ENVIRONMENT`.** A service that is strict through its own variable would start on HS256. Put the check in a function `require_strict_token_settings(settings)`: `model_post_init` calls it when `is_strict_environment()`, and `start_service_tokens` (`runtime/bootstrap.py`) calls it when `spec_is_strict(spec)`.
- `start_service_tokens` answers every failure with "check AUTH_SECRET_KEY" and logs only the class. Name the variable: raise a `TokenKeyConfigError(ValueError)` whose text holds variable names only, and put that text in the `StartupDependencyError`.
- A pydantic error quotes its input: set `hide_input_in_errors=True` on `AuthSettings` and `ServiceKeySettings`.
- Existing strict tests boot with HS256 and will go red (list below).

**Files:** the brief's, plus `src/solace_infrastructure/runtime/bootstrap.py`, `src/solace_security/__init__.py` if it exports, `tests/bootstrap/conftest.py` (fixtures `strict_secrets` and `fakes`: an RS256 keyset and a service keyring, generated once per session), `tests/bootstrap/test_mvp_332_w1_wiring.py`, `test_mvp_055_codec_warmup.py`, `test_mvp_091_audit_wiring.py`, `test_mvp_349_secret_source_guards.py`, `test_mvp_186_revocation_wiring.py` (each only if red), `services/user-service/tests/test_mvp_035_verification_email.py` and `test_mvp_107_runtime_adoption.py` (strict starts), `services/notification-service/tests/test_ws13_f1_crisis_guard_wiring.py`, `tests/solace_security/test_mvp_186_shared_revocation.py`. Grep `ENVIRONMENT` with `AuthSettings` in all suites before you report.

**Dependencies:** 07.3, 07.5 are in. Landing: **03.14** (compose, contract, generators) first or in the same push; [integrator] 08.19 with or after this task. [integrator] A blank `SERVICE_TOKEN_PRIVATE_KEY_PEM` or `SERVICE_TOKEN_PUBLIC_KEYS_JSON` means "no key" (plain dev mounts files that hold only a line break); only one of the two is a partial keyring. Generated dev files (`docker-compose.secrets.yml`) will hold both, so there service tokens turn RS256 while user tokens stay HS256: test that mix. 03.14's section now names these files; the older text: tell 03.14's builder that its file list lacks `scripts/test/gen_e2e_env.py` with `tests/scripts/test_mvp_039_gen_e2e_env.py` (`AUTH_PRIVATE_KEY_PEM` is in `UNSET`), the two rows `strict_default: HS256` / `"true"`, and `tests/deploy/test_mvp_352_deploy_runbook.py`, which forbids `generate_jwt_keys` in the runbook because the script prints the key today.

**Rulings**
1. Refuse partial keys in strict: a private key without its own public key in `SERVICE_TOKEN_PUBLIC_KEYS_JSON`, a private key that does not match that public key, a `kid` that is no `ServiceIdentity`, or a user `kid` that equals a service name. Outside strict a partial keyring raises too: a half-configured key must not fall back to HS256.
2. Service `kid` = service name, so a key has no overlap at rotation: rotate by replacing key and keyset and restarting the stack - one host, tokens live 60 minutes - cost if wrong: a second kid form later.
3. `get_or_create_token` for another name than its own raises when a keyring is there. In development without service keys everything stays HS256: the compose defaults must boot.
4. The script writes PEM values on one line with `\n` escapes, the format of the registry (`_normalize_pem` reads both); the brief's `startswith` still holds. Files 0600, directory 0700, no key on stdout, old printing mode removed (hand-off 950).

**Traps:** the lookup is service keyset first, then user keyset; a service key must not verify an `access` token and a user key not a `service` token. `test_service_token_stays_hs256_and_verifies_even_with_flag_off` stays green because it has no keyring and no strict environment. RSA generation costs about 0.2 s a key: share fixtures. `ServiceKeySettings` prefix `SERVICE_TOKEN_` does not collide with `SERVICE_AUTH_`.
**Hand-offs:** 950.
**Proof:** new file, `tests/solace_security`, `tests/bootstrap`, `tests/integration`, user-service and notification suites; with 03.14 one strict boot of the stack and one chat turn.

## WS-08.19 (ready-with-addenda; [integrator] same worktree as 07.10, after 03.14 on the branch)

**Stale in the brief**
- `test_rs256_issuer_migration.py` needs no change: every test there passes the flag explicitly. Do not declare it unless it goes red.
- The composition is `identity_wiring.py:140-192`; it is "moved" already. Strict there is `_is_strict(runtime.spec.environment)`.
- Strict starts in `tests/test_mvp_107_runtime_adoption.py` (`_strict_composition` and one test above it) and `test_mvp_035_verification_email.py:319` need RS256 variables now.
- The fail-soft block in `JWTService.__init__` catches an error that `KeyManager(...)` never raises. The real check belongs into `build_jwt_service`.

**Files:** `services/user-service/src/infrastructure/jwt_service.py`, `src/identity_wiring.py`, `src/api_auth.py` (JWKS, ruling 2), the two test files above, new `tests/test_mvp_209_user_token_rs256_strict.py`, `docs/api/auth.md` (one line on keys).
**Dependencies:** 07.10. 03.14 for a running strict stack, not for the build. 08.18 lane only.
**Rulings**
1. Strict also refuses a private key that does not belong to `AUTH_PUBLIC_KEYS_JSON[AUTH_ACTIVE_KID]` - otherwise every token this service signs is refused everywhere.
2. `/.well-known/jwks.json` publishes the keyset of the running `jwt_service`, not a new `KeyManager.from_settings(AuthSettings())` on each call: in development with RS256 and no keyset that makes a new key each time, which never matches.
3. `IdentityConfigError` is raised by `build_jwt_service`; `start_identity` turns it into `StartupDependencyError("token_signing_keys", <text>)`, as the OAuth settings do.

**Traps:** check the four variables in the brief's order before `AuthSettings()`; its own strict check (07.10) would otherwise win with another text. The error names a variable, never a value. The test's `missing=` cases must still see the variable absent: `AuthSettings` reads `.env` from the working directory, so change into `tmp_path`.
**Hand-offs:** none.
**Proof:** new file, user-service suite, `tests/bootstrap -k user-service`.

## WS-08.20 (ready-with-addenda)

**Stale in the brief**
- `user.set_password_hash` + `update(user)` does not exist. Use `user_repository.replace_password_hash(user_id, old_hash=user.password_hash, new_hash=...)`; False means the account or its password changed meanwhile: 400 `CHANGE_FAILED` (the code the service uses today; document it).
- The route now has a second path that the brief would delete: `_is_password_now` answers a repeated request after a 503 with success and ends the sessions again. Keep it.
- **That path is a guessing oracle:** a wrong `current_password` with a guess in `new_password` gives 204 when the guess is right, and nothing counts. Order: check the current password; if wrong, check `new_password` against the stored hash; if that fails too, `record_failure`.
- `docs/api/auth.md` has the route's section already; change its table.

**Files:** `services/user-service/src/api_auth.py`, `docs/api/auth.md`, new test; `services/user-service/tests/test_api.py` only if its hand-built state has no `step_up_guard` (else 503), and 08.14's audit test for the changed order.
**Dependencies:** 08.14 (audit rows in this route); 08.18 only for the shared validator; 08.19 lane only.
**Rulings**
1. Keep `UserService.change_password`; the route no longer calls it - tests use it, and the owner wants no needless deletion.
2. No code is asked here from a user with a second factor: the session has passed it and the current password is proven. Hand-off 898 stays for later routes with a `sensitive` token.
3. A successful change marks the user's unused reset tokens used, if 08.18 is in - an old reset link must not undo it - cost if wrong: one call.
4. A token without `sid` is 401 `INVALID_TOKEN`, as in reauth.

**Traps:** hash only after the check (the RED). The fifth failure writes `AUTH_TOKEN_REVOKED` with `stepup_failures`, as reauth does. The brief's shared-budget test needs three reauth failures below the limit of 10 a minute: fine without the limiter in tests.
**Proof:** new file plus the oracle case, user-service suite, real infra `identity-auth-mfa`.

## WS-07.11 (ready-with-addenda; build now, land after 08.16+08.17)

**Stale in the brief**
- `can_access_subject` also checks `token_type is ACCESS` and `via_service is None`; add `principal.mfa is not True` with its own log reason `"mfa"`.
- **Admin erasure routes bypass both functions.** An admin without MFA can erase another user's data in memory (`api.py:104`), therapy (`api.py:476`), personality (`api.py:369`) and, until 16.14 lands, diagnosis (`api.py:314`). D-08 forbids it and no task has it: they belong here.
- Hand-off 570 (R-18-06): the eight `require_roles(*ANALYTICS_READ_ROLES)` in analytics.

**Files:** the brief's, plus `services/memory_service/src/api.py`, `services/therapy_service/src/api.py`, `services/personality_service/src/api.py`, `services/analytics-service/src/api.py`. Pinned tests whose staff principals need `mfa=True`: `services/memory_service/tests/conftest.py` (`memory_api`, one line), `services/therapy_service/tests/test_gdpr_erasure.py` (`_FakeUser`), `services/personality_service/tests/test_gdpr_erasure.py`, `test_ws18_f1_access_audit.py`, `services/analytics-service/tests/test_api.py`, `test_mvp_109_no_payload_logging.py`, `test_mvp_234_staff_only_reads.py`, `test_mvp_235_ingest_payload.py`, `test_mvp_237_event_time.py`, `services/user-service/tests/test_mvp_120_user_lookup_scoping.py` (line 27), `tests/realinfra/service-auth-authz/test_mvp_120_subject_access_checker.py` (line 140), `tests/realinfra/memory-service/test_mvp_120_clinician_scope_pg.py`, and the clinician cases that 15.15 and 16.14 add.

**Dependencies:** 07.8 is in. 16.14 and 15.15 (W3) before the last regression. 08.16+08.17 before landing.

**Rulings**
1. One method on `AuthenticatedUser`: `has_role_with_mfa(*roles) -> bool`, used at the in-handler checks; a refusal there keeps its present 403.
2. `require_mfa_for_roles` refuses an empty role list (`ValueError`), like `require_service_permission`, and carries `__solace_mfa_roles__`; `require_roles` carries `__solace_roles__`. 07.9 uses both to find a staff route without MFA.
3. Analytics asks for MFA for `admin` and `superadmin`. A role list is checked by `any`: a user who is also a clinician needs MFA on every route guarded this way.

**Traps:** `mfa` must be `is True`. `JWTManager.create_access_token` cannot set `mfa`: tests encode the token themselves. An on-behalf-of principal has role `user` and passes; keep the brief's test. The user themself never needs MFA for their own data.
**Hand-offs:** 567, 570.
**Proof:** new file, `tests/solace_security`, the suites of memory, therapy, personality, analytics and user-service, the two real-infra files.

## WS-13.16 (ready-with-addenda)

**Stale in the brief**
- The three routes share one dependency, `_clinician_id` (`api.py:540`): one edit there, not three. Role first, then MFA.
- `api.py` has stubs for a missing `solace_security`; add `require_mfa_for_roles` to the import **and** a stub that returns `get_current_user` (it raises). `test_without_solace_security_the_link_still_acknowledges...` imports the module without the package and breaks otherwise.
- The new test needs `sys.path.insert(0, str(Path(__file__).parent))` before the helper imports, as `test_mvp_082_acknowledgement_api.py` has.
- `GET /channels` (`api.py:466`) is an admin route with a role check in the handler: same MFA rule.

**Files:** `services/notification-service/src/api.py`; tests `test_mvp_082_acknowledgement_api.py` (harness and line 380), `test_mvp_091_alert_audit.py` (line 296), `test_mvp_153_health.py` (line 27), `test_api.py` (admin principals), `test_mvp_157_send_endpoints.py` only if red; new `test_mvp_344_ack_api_mfa.py`; `docs/runbooks/clinician-onboarding.md` if 08.16 did not change it.
**Dependencies:** 07.11. Not 13.15 (in). Land after 08.16+08.17, or a clinician can only use the link.
**Rulings**
1. The two link routes get no new dependency of any kind.
2. **Say who the patient is after a successful acknowledgement** (hand-off 397): the answer of `POST /{alert_id}/acknowledge` gets `user_id`, only when the caller is a clinician and `acknowledged_by` is them; else null. A page without the patient's consent names nobody, and D-21 gives exactly this clinician 72 hours of access that they cannot use today. Read it with the guarded lookup that the audit already makes; a failed lookup gives null, never an error - cost if wrong: one field. Tell the reviewer: privacy lens.

**Traps:** MFA can never delay a page or the link. A refusal is 403, not 401: a 401 makes clients log out during an incident.
**Hand-offs:** 397 closed by ruling 2. 382 (level with acknowledge-by-id) stays open: it needs a change of both repositories; see the last section.
**Proof:** new file, notification suite, `tests/contracts`.

## WS-14.21 (ready-with-addenda)

**Stale in the brief**
- "The W1 admin tests already mint `mfa: true`" is true for tokens (`test_mvp_103_roster_api.py`, `test_mvp_105_audit_events.py`, `test_mvp_029_erasure_fanout.py`) but not for the override in `test_mvp_106_transactional_signup.py:282`: add `mfa=True` there.
- `api.py` imports `require_roles` from the shared middleware; import `require_mfa_for_roles` next to it. The five routes are lines 594 to 707.
- `UserService(erasure_request_repository=InMemoryErasureRequestRepository())` in the brief's test fits today's signatures.

**Files:** `services/user-service/src/api.py`, `services/user-service/tests/test_mvp_106_transactional_signup.py`, new `tests/test_mvp_103_admin_mfa.py`, `docs/runbooks/clinician-onboarding.md` (the admin commands need a token with MFA).
**Dependencies:** 07.11; 14.8, 14.16 in. Lands after 08.16+08.17.
**Rulings:** one module constant `_ADMIN_MFA = Depends(require_mfa_for_roles("admin"))`, given to each route as `dependencies=[_ADMIN_MFA]`, so no handler signature changes. The internal service routes stay without it: they take service tokens.
**Traps:** the real app wraps the error as `{"error": {"code": ...}}`; the brief's bare app shows `detail`. Both are right. The provisioning CLI is not a route and needs no factor: whoever can run it holds the host.
**Hand-offs:** 824.
**Proof:** new file, user-service suite, `tests/contracts`.

## WS-07.9 (blocked until 16.12, 18.8 and the therapy guard are in; write it now)

**State today** (`w3final`): guarded: safety, memory, notification, user, analytics, orchestrator (no service-only route). Unguarded: personality `/style`, `/adapt`, `/detect`, `/profile/update`, `/status` (WS-18.8), diagnosis `/status` (WS-16.12), **therapy `/status` (`api.py:514`): no task has it.** The request to WS-15 was never planned.

**Stale in the brief**
- `PYTHONPATH` uses `;`: write `os.pathsep.join(...)`.
- Importing the apps needs more variables than `AUTH_SECRET_KEY`: take the list of `_probe_env()` in `tests/bootstrap/test_service_conformance.py`. Run with `cwd=tmp_path`, so that no `.env` is read.
- The RED tree: `git archive 1a720d3 | tar -x -C <scratch dir>` (07.4 is in it, the service edits are not), copy the test there and run it with `PYTHONPATH` on that directory. Expect safety, personality, analytics, therapy, diagnosis and memory red.

**Files:** new `tests/security/test_mvp_314_service_routes_guarded.py`; plus, by ruling 1, `services/therapy_service/src/api.py` and one therapy test.
**Rulings**
1. [integrator] The therapy guard goes to **15.11** (W2, not started: it edits `api.py` and verifies the orchestrator contract), not to 15.15+15.23, which end the longest chain; if 15.11 has closed without it, into this task: `Depends(require_service_permission(ServicePermission.READ_THERAPY.value))` on `/status`. Only the orchestrator holds the grant, and nobody calls the route.
2. Second assertion in the same subprocess: every route whose dependency tree has `__solace_roles__` with `clinician`, `admin` or `superadmin` also has `__solace_mfa_roles__` that covers them (07.11, ruling 2). A new staff route without MFA then turns this red.
3. Third: no module of the nine services calls `AuthenticatedService.from_payload` (Ruling WS-07.4, progress.md:481).

**Traps:** two separate assertions, so that a red says which. Nine imports, one process at a time.
**Hand-offs:** 410, 414 (memory: done).
**Proof:** the file, `tests/security`; it is already in `scripts/ci/suites.py`.

## Work no task owns

- **Therapy `GET /status` without a permission check** (above).
- **Lost second factor:** no route or command removes a factor or makes new recovery codes. A clinician who loses phone and codes is locked out for good; only the acknowledgement link still works. Proposed small task WS-08.F1 before the pilot (Opus): operator command `scripts/reset_mfa.py --user-id`, on the pattern of `provision_clinician`, which calls `delete_for_user`, ends all sessions and writes an audit row; plus `POST /auth/mfa/recovery-codes` with a `sensitive` reauth token.
- **Level with acknowledge-by-id** (hand-off 382): a clinician can acknowledge a level that rose after they opened the list. Proposed small task WS-13.F4 (Opus, Docker): optional `level` on `POST /{alert_id}/acknowledge`, checked in the UPDATE of both repositories, 409 when it is not the current one.
- **Harness:** `solace_testing.e2e.provision_clinician` must enroll and verify; every crisis E2E uses it. [integrator] Commit 05.18a in the 08.16+08.17 lane, landed with it.
- [integrator] Done: 03.14's section has the E2E env generator.
- Two factors at the same time, a mail "a second factor was added", and ending the other sessions after enrolling: comfort, after the pilot.

# Area: safety-notification


Checked 2026-12-24 against `wt/w3final` (`86d3ed2`: W1, 55 W2 tasks, and the held W3 stack with 12.12, 13.14, 13.15, 05.14, 14.13, 14.16). I read code and ran no test. Read after the
brief and `phaseB-common.md`; where this file corrects the brief, it wins. A proposed ruling counts only once it is in `ledger/progress.md`. Crisis phrases are cited by rule or test id only.
No task here needs AWS. No task needs an owner answer. All six are W5; none waits for an unfinished W2 task.

## Order and shared files

| Lane | Order | First possible start |
|---|---|---|
| Safety | 12.13, [integrator] 12.14 in one run with 08.15 (both are small slot amendments: one `tests/migrations` run and every database is recreated once), then 12.15 alone, 12.16 | as soon as the held W3 stack (12.12, 05.14) is the base |
| Notification | 13.17, 13.18 | as soon as 13.14 and 13.15 are the base |

- 12.13 first: it is a deletion, and 12.15 edits two of its files (`infrastructure/__init__.py`, `test_mvp_083_..._detector_fusion.py`). The plan has no edge between them; only the lane does.
- 12.14 may run beside 12.13 (no shared file). 12.15 needs the table. 12.16 is a real successor of 12.15.
- 13.17 before 13.18: both edit `channels.py`/`main.py`/`service.py`. WS-13.16 (W4, MFA) shares only `api.py` with 13.18 and the suite; the plan's edge 13.16 > 13.17 is lane order. If 13.16 is late, 13.17 can go first.
- The safety and notification lanes share one file: `docs/CLINICAL-VALIDATION.md` (12.15 edits 11.4 and 11.10; 13.17 edits 11.5 and 11.10). The second to land rebases and runs both `test_ws12_f2_clinical_record.py` files again.
- W4/W5 tasks outside this area that share files: WS-01.10 (locks, 12.13), WS-03.15 (`env-contract.yaml`, safety `README.md`, 12.13), WS-01.11 (measures safety coverage: run it after 12.13).

## Applies to every task here

- Commands: `/home/user/Solace-AI`, `PYTHONPATH="$PWD:$PWD/src" ENVIRONMENT=test TELEMETRY_ENABLED=false .venv/bin/python -m pytest <path> -o "addopts=" -p no:logging -q`; real infra adds `SOLACE_REQUIRE_REALINFRA=1`. Checkpoint with
  `python3 docs/mvp/exec-state/tools/mvp_exec.py checkpoint "<task>:head"`. The PowerShell lines and `D:\` paths in the briefs are dead. No git writes.
- All line numbers in the briefs are of October. Use the names.
- Logs: `error_type` only; never a level next to a phone number or address, never `str(e)`.
- `services/notification-service/tests` and `tests/realinfra/notification-alert-delivery` import `src.*`: each its own pytest process.
- Doc edits in `docs/CLINICAL-VALIDATION.md` are pinned sentence by sentence. Change the sentence and its entry in the test together; do not delete a check. Quote no phrase of the phrase set (`test_these_sections_quote_no_phrase_of_the_phrase_set`).

---

## WS-12.13 (ready-with-addenda)

**Stale in the brief**
- Dependencies 12.6, 12.17 and 12.18 are done. Nothing in `src` imports the engines except `ml/__init__.py`, `infrastructure/__init__.py` and the two deprecated shims (`src/db`, `src/observability`).
- The third test is **green today**: `README.md` never says "ContraindicationChecker". Assert instead that none of `contraindication.py`, `keyword_detector.py`, `pattern_matcher.py`, `sentiment_analyzer.py`, `Sentiment Analysis`, `spacy`, `/safety/crisis/detect`, `/safety/escalation` is in the README. Rename the test accordingly.
- "The autouse fixture keeps only the `llm_assessor` patch": there is no such patch. The whole fixture `container_equivalent_ml` goes in both files.
- "Legacy coverage does not read the deleted JSON": **wrong**. Three tests outside the brief read it live, and one needs the regexes and one the LOW and ELEVATED words, which `legacy_terms_v0.yaml` does not hold:
  - `tests/clinical/test_lexicon_legacy_coverage.py` (`_keywords_json_terms`, `_patterns_json_explanations`, `_legacy_regexes`)
  - `tests/integration/test_crisis_flow.py::...::test_every_keywords_json_critical_phrase_screens_high_or_above`
  - `services/safety_service/tests/test_mvp_083_084_086_178_182_detector_fusion.py::test_mvp_030_a_weaker_word_next_to_a_crisis_never_lowers_it`
- `clinical_lexicon.json` is really unused: its terms are frozen in `test_legacy_term_frames.py`.
- `test_mvp_271_no_private_pool.py` imports `infrastructure.database` at module level: remove that import, `_Pool` and the last test; keep the scan and its snippets.

**Files:** the brief's list, plus
- `tests/clinical/legacy_v0/keywords.json`, `tests/clinical/legacy_v0/patterns.json` (moved, byte for byte), and the three tests above (path only)
- `requirements.in`, `requirements.lock`, `requirements-dev.lock`, `services/safety_service/requirements.txt`, `tests/build/test_mvp_005_dependency_lock.py` (lines with `flashtext`: `IMPORT_TO_DIST` and the required list; add `flashtext` to the banned names)
- `deploy/env/env-contract.yaml` (row `SAFETY_ML_EXTRAS_ENABLED`, "retired with WS-12.13") and `tests/deploy/test_mvp_042_notification_env.py::test_names_compose_must_not_set_are_registered_but_never_set` (its name set)
- `docs/CLINICAL-VALIDATION.md` only if you name the new path of the JSON files (line of `legacy_terms_v0.yaml` in 11.1); the sentence is true as it stands, so leave it.

**Real dependencies:** none open. Base: the held W3 stack, because 12.12 changed `infrastructure/gdpr.py`. W2: none. [integrator] Not 15.17 either: therapy answers request R-12-8 in its own library and imports nothing from this engine (checked). WS-01.10 compiles the same locks: land this task first.

**Rulings to take**
1. **Move the two JSON files to `tests/clinical/legacy_v0/` instead of deleting them.** Why: they prove that lexicon v1 is not weaker than the old lists; the snapshot lacks the regexes and the lower tiers, and the rulings of 2026-12-01 ask for a frozen source. The service still loses them. Cost if wrong: two small test files.
2. Drop `flashtext` here (`handoffs.md:140`). Recompile with the exact command in the header of each lock, with the present lock as the `-o` file, so that uv keeps every other pin. The lock diff may hold only `flashtext` lines. If anything else moves, stop and hand the locks to WS-01.10. Cost if wrong: every image is rebuilt once.
3. Remove the env row (not `retired: true`): no reader, never set by compose. Cost: a developer's old variable is ignored.
4. The tables `contraindication_rules`, `rule_alternatives`, `rule_prerequisites` (slot 001) and `contraindication_checks` stay, and so does the eraser of `contraindication_checks`. Why: D-01 lets each slot be changed by its owner only, and the erasure must cover a table that exists. Cost: three empty tables.
5. `infrastructure/telemetry.py` stays: `llm_assessor.py` uses it.
6. Deleting is covered by D-19 and the approved plan, as in the ruling for WS-12.9 (`progress.md:1570`). Name the deleted files in the report, so that the controller can tell the owner.

**Traps**
- **Do not touch `src/solace_clinical/crisis_lexicon_v1.yaml`**, although its header names the old paths as sources. One changed byte invalidates the lint digest beside it: `test_lexicon_lint_digest.py` goes red and every service runs the full lint at start.
- `(SERVICE / "src/db").exists()` stays true when `__pycache__` is left behind. Check for `*.py`, `*.json`, `*.sql` files under each path, not for the directory.
- The import scan must also read `ast.Import` and the names of `from . import x`.
- Keep the second assertion on a floor: `len(words) > 30` in the fusion test and `len(_keyword_set_terms()) == 19` must not change.
- `Layer2ProcessingGuard` in `crisis_detector.py` (contraindicated technique raises one band) is live and tested. It is not the dead engine: README and grep must not sweep it away.
- README: rewrite the section "4-Layer Crisis Detection", "Batch 3.3", "Performance", "Testing" and the wrong endpoint paths (`handoffs.md:853`). Real paths: `/api/v1/safety/check`, `/detect-crisis`, `/assess`, `/filter-output`, `/escalate`, `/resources`. Port 8002, not 8003.
  WS-03.15 expects one line there that `/metrics` is served by the runtime.

**Hand-offs to tick:** `handoffs.md:140`, `:141`, `:853`; rulings `progress.md:521`, `:545`, `:618` are met.
**Proof:** the new file, the safety suite, `tests/clinical`, `tests/integration/test_crisis_flow.py`, `tests/build/test_mvp_005_dependency_lock.py`, `tests/deploy/test_mvp_042_notification_env.py` with `tests/deploy/test_env_contract.py`, `tests/test_syntax_and_imports.py`. The image build is proven at the barrier. Record the drop in the test count (six files).

---

## WS-12.14 (ready-with-addenda; Docker)

**Stale in the brief**
- `upgrade()` now also puts five tables under RLS after the W1 columns. Add the new table after that loop; drop it first in `downgrade()`.
- Policy name: every table uses `<table>_by_user`, not `..._owner`, and `test_mvp_041_table_forces_rls_with_one_policy_for_all_commands` checks that form.
- `pg_migrated.app_pool` is the `default` pool of `ConnectionPoolManager`. The raw pool sets no user context, so the brief's `set_config(..., true)` inside a transaction is right for these tests.

**Files:** `migrations/versions/014_safety.py`, the new test. Nothing in `tests/migrations`: `_rls_audit` finds the new table by itself and is green when it is under FORCE RLS. Do not add it to `RLS_DEFERRED`.

**Real dependencies:** 12.4 (done). W2, W3: none. Shares slot 014 with nobody.

**Rulings to take**
1. `user_id` gets a foreign key to `users.id` with `ON DELETE CASCADE`, as the newest per-user tables do (019, 021). Why: one form, and a hard-deleted account leaves nothing. It is **not** the erasure: `delete_user` anonymises the row in `users` and keeps it (14.16), so 12.15 must delete. Cost if wrong: a check for a user without a row in `users` keeps its state only in memory.
2. Policy `safety_user_risk_state_by_user`. Cost: none.
3. No CHECK on the level columns. Why: a refused row loses the crisis watch. Cost: a wrong level text would be stored; the code reads an unknown level as "no watch", so 12.15 writes only `CrisisLevel` values.
4. Copy the `_NULLIF_PREDICATE` constant for USING and WITH CHECK. No new predicate text.

**Traps**
- With the foreign key each test needs a row in `users`: copy the `users` fixture of `test_mvp_041_safety_rls.py`, with its cleanup.
- `pg_policies.qual` is normalised by Postgres; `"NULLIF" in qual` works, equality with your source text does not. Check `with_check` too.
- `ARRAY(String(16))` needs the server default `'{}'::character varying[]`; the plain `'{}'` of the brief also works in a column default.
- The schema check cannot see an amended slot: every database at head must be recreated after this lands. Say so in the report.
- `test_mvp_105_downgrade_to_011_...` compares the whole schema: a forgotten drop is red there.

**Proof (Docker):** the new file, `tests/realinfra/safety-detection-lexicon`, `tests/migrations`.

---

## WS-12.15 (ready-with-addenda; Docker)

**Stale in the brief**
- `service.py` was rewritten by 12.9 to 12.12. Per user it now holds **five** stores: `_conversation_history` (texts), **`_recent_turns` (turn id and text; it holds message text too, and the brief misses it)**, `_user_risk_history`, `_turn_readings` (codes only), `_assessment_cache` (codes only), and `_pending_records` (ids and codes). Replacing only `_conversation_history` leaves the text in memory.
- `/check` may take 2 s in all: 1.5 s for the model and 0.3 s for the record. The brief gives the load and the save no limit, so a silent database would stop crisis answers.
- `/detect-crisis` and `/assess` pass texts of the caller: `detect(conversation_history=...)` and `analyze_trajectory(texts, level)` must stay for them. `recent_levels` is an additional argument.
- `RiskState` must live in the domain, not in `infrastructure/repository.py`: `domain/service.py` would import the infrastructure, which imports `domain/entities.py`, whose package imports `service.py` (a cycle).
- The erasure store list is built by `build_user_data_erasure(*, escalation_repo, clinical_tables, purge_in_memory)` and is a contract (05.14).
- Same-turn repeats exist now (`turn_id`, 12.9/12.10): one turn is one entry in the state, and the brief does not say so.

**Files:** the brief's list, plus
- `services/safety_service/src/domain/risk_state.py` (new: `RiskState`, Protocol `RiskStateRepository`), `services/safety_service/src/domain/factory.py` (`build_risk_state_repository(pg_pool)`), `services/safety_service/src/infrastructure/__init__.py`
- `tests/contracts/events/safety__user/user.erasure.completed.json` and `ERASURE_STORES` in `tests/contracts/test_event_contract_files.py` (`handoffs.md:1010`, `:1025`)
- pinned tests in `services/safety_service/tests`: `test_mvp_089_erasure_wiring.py` (`STORES`, `STORES[1:5]`, `_Tables`, `_users_in_memory`, the count 5, `_update_conversation_history` at the wiring test), `test_gdpr_erasure.py` (`_Tables`, store names),
  `test_mvp_085_087_177_179_181_escalation_records.py` (`_Detector.detect` takes named arguments only: add `**kwargs`; `test_the_same_turn_twice_counts_as_one_message...`, `test_another_text_under_the_same_turn_...` read `_conversation_history`), `test_service.py` (`test_conversation_history_management`, `test_risk_history_updates`)
- `tests/realinfra/safety-detection-lexicon/test_mvp_041_safety_rls.py` (`report.deleted`), `test_mvp_089_erasure_pseudonymize.py` (`stores ==`, `total_deleted == 4`)
- `docs/CLINICAL-VALIDATION.md` 11.4 (watch bullet), 11.10 (Trajectory, Watch, Restart, questions 5 and 6) with `tests/clinical/test_ws12_f2_clinical_record.py` (`"process memory"` in `test_each_crisis_watch_...`, `test_11_4_...`, three STATEMENTS, the trajectory number tests)

**Real dependencies:** 12.14; **12.12, 14.13 and 05.14 (W3, held)** for the erasure and its contract. W2: none open. WS-14.F3 (W3) is the net for rows that come after the erasure: this store must be safe to delete twice.

**Rulings to take**
1. **No text in memory.** `_recent_turns` keeps `(turn_id, digest, level, has_listed_word)`; the digest is `blake2b(text, key=<random per process>)` and only finds a repeated check. `_conversation_history` goes. Cost if wrong: none; a repeated check is still one message.
2. **The new rule adds to the old one; it does not replace it.** Old: more than 60 % of the last five messages, this one included, hold a listed word (now a boolean per message, process memory, as today). New: at least 3 of the last 5 **earlier** levels are LOW or above (durable). Either one raises ELEVATED by one band, at most HIGH.
   Why: with the brief's rule alone two ELEVATED messages in a row would no longer page, which weakens a crisis signal before any clinician has signed (X-15). Cost if wrong: two rules for the clinician to read, and some extra pages; add one sentence to question 6.
3. `recent_levels` holds only earlier `pre_check` turns, one entry per turn with its highest **final** level, NONE included. Why: the current message would count twice, a reply of the assistant is not the user, and a final level is never below the lexicon level. `test_mvp_090_the_service_feeds_the_watch_with_its_own_history` must stay green unchanged. Cost: none.
4. **The check never waits for the risk state.** Load only when this process has no state for the user, at most 0.1 s through `_run_within`. Save in the background: start it before `_record_or_retry`, then wait for it no longer than `_record_timeout_seconds` counted from its start. A failure logs WARNING `risk_state_unavailable` with `error_type`. Why: the crisis answer comes first. Cost if wrong: after a crash right after an answer the watch of that turn is missing.
5. A failed load is **not** an empty history. Keep the state marked as not loaded, try again at the next check, and merge then (newer crisis wins, higher count wins). Cost: one more short wait per check while the database is down.
6. The upsert merges in SQL: `last_crisis_*` only when the new time is later or the old one is NULL, `crisis_events = GREATEST(...)`, `recent_levels` from the new row. Why: a service that starts during an outage would otherwise overwrite a stored crisis with "none". Cost: none.
7. `crisis_events` counts turns, not calls: a repeated check of a turn counts once. Cost: a lower number than today, which nothing reads.
8. The erasure deletes through `SafetyClinicalTablesEraser.delete_risk_state` (same `_delete`, store name `safety_user_risk_state`), registered after `safety_in_memory_state` and before `escalations`. Do not add a second DELETE to the repository. Cost: a name of the brief is missing.
9. Dev without a pool: `risk_state_repository=None`, state in memory as today. Strict without a pool does not start already.

**Traps**
- **A save in flight brings the row back after the erasure.** Keep the running save per user; `purge_user_count` drops the state, then cancels and awaits that save. `purge_user` (last step) finds a state again when a check ran meanwhile: raise as it does for late records, so that the event is redelivered.
- Read the state again after `await detect(...)` before you change it: two checks of one user can run at once.
- `with acting_as_user(user_id):` must surround `acquire()`, because the pool sets the user when it hands out the connection. A background task copies the context when it is created: open `acting_as_user` inside the repository methods. Without a user a SELECT returns nothing and looks like "no history".
- `_in_crisis_watch` takes a dict with ISO text and is used by `/detect-crisis` as well: convert `RiskState`, do not change the reader. It treats an unusable time as recent; keep that.
- The brief's scan of `vars()` must not walk into `_crisis_detector` or `_lexicon_detector`: the lexicon itself holds the word. Scan the service's own containers and `RiskState`.
- `get_status()["active_users_monitored"]` counts `_conversation_history`: count the states.
- `flush` at shutdown already waits for `_background`; keep the save in that set.
- The brief's pool test must first prove that a check set the user (read a row), or it passes for nothing.

**Tests to add:** the load hangs: `/check` answers within its budget and the crisis is still recorded and paged; the save fails and the record is still published; a load that failed does not overwrite the stored crisis; a save during the erasure leaves no row; two ELEVATED listed-word turns still give HIGH; three earlier LOW turns after a restart and then an ELEVATED one give HIGH; erasing twice deletes 1 and then 0.
**Hand-offs to tick:** `handoffs.md:1010` (its 12.15 half), `:1025`; the restart half of question 5 in 11.10.
**Proof:** both new files (Docker), the safety suite, `tests/clinical`, `tests/contracts`, `tests/integration/test_safety_service_e2e.py`, `tests/integration/test_crisis_flow.py`, `tests/realinfra/safety-detection-lexicon`, `tests/bootstrap -k safety`. Review with a crisis lens and a privacy lens.

---

## WS-12.16 (ready-with-addenda)

**Stale in the brief**
- `_assessment_cache` already drops entries older than 300 s, with a full scan on every write; it has no cap. `_turn_readings` (10,000 turns) and `_pending_records` (10,000) are capped since 12.9. The uncapped ones are `_user_risk_history` (12.15's state), `_recent_turns` and `_assessment_cache`.
- Request R-12-6 is delivered: both variables are in `env-contract.yaml`, `docker-compose.yml` and `test_mvp_042_notification_env.py` with 10000 and 86400. No deploy file to declare.
- `SafetyService` has no clock parameter: add `clock: Callable[[], datetime] | None = None`, keyword, and use it for the state and the cache, not for the monotonic retry clock.

**Files:** the brief's two, plus `services/safety_service/tests/test_mvp_089_erasure_wiring.py` only if its purge count changes, and `docs/CLINICAL-VALIDATION.md` 11.10 only if 12.15 left a sentence that the memory grows.

**Real dependencies:** 12.15.

**Rulings to take**
1. Keep the attribute name `_user_risk_history` in 12.15, so that the brief's tests hold. Cost: none.
2. **Never evict `_pending_records`.** They are pages that are not stored yet. Leave its cap and its CRITICAL log as they are. Cost: none.
3. The service refuses to be built when `state_ttl_seconds` is shorter than `crisis_watch_seconds` (both `Field(gt=0)`). Why: the watch would end early without a word. Cost: one configuration error at start-up.
4. One cap for all three stores, eviction by the oldest **write**, from the front of the `OrderedDict`; no full scan. The 300 s of `assessment_cache_ttl_seconds` stay for that cache. Cost: none.
5. An evicted user is loaded from the table at the next check. Where there is no table (dev), the state is gone; that is what the cap means.

**Traps**
- Evict `_recent_turns` and the state of one user together, or a repeated check counts twice.
- An entry whose save is still running may be evicted; the save holds its own value.
- With `max_tracked_users=1` a check must not evict the user it is about.
- `_get_cached_assessment` has no caller: the cache is written and never read. Cap it as the brief says and note it; do not remove it in this task.

**Proof:** the new file, the safety suite, `tests/integration/test_safety_service_e2e.py`.

---

## WS-13.17 (ready-with-addenda)

**Stale in the brief**
- `crisis_paging.py` is much larger: `_send(mail, recipient)` claims, renders, sends, counts, records and writes one audit row (13.15); `_CHANNEL`, `_count_failed()` and `_audit_page()` are fixed to e-mail. `Notifier` is a Protocol with `render` and `deliver_one` only: add `channel_registry`.
- `clinicians` without an e-mail address never become recipients (`_recipients`), so an SMS always goes beside a mail. The fallback mailbox has no phone number.
- The delivery record needs no change: `claim(..., channel="sms")` is its own row (unique index on alert, page, recipient hash and channel). The alert rule `CrisisAlertDeliveryFailed` already groups by channel.
- `SMS_*` settings, the strict check `_sms_problem` and the secret file are in place, and SMS is off by default.
- `NONE_REPORTED` is still in `crisis_paging.py`; three hand-offs give its removal to the next task that edits the file: this one.

**Files:** the brief's list, plus
- `services/notification-service/src/domain/service.py` (ruling 3), `services/notification-service/src/main.py` (ruling 5)
- `services/notification-service/tests/test_mvp_011_064_crisis_paging.py` (the two `"none reported"` cases become `NOT_CLASSIFIED`), `tests/test_if20_safety_event_consumer_contracts.py` (`NOT_CODES`), `tests/test_ws12_f2_clinical_record.py` (import and one test of `NONE_REPORTED`; a STATEMENTS entry for each new bullet of 11.5; the SMS text in 11.10)
- `services/notification-service/tests/test_mvp_091_alert_audit.py` (one case for the SMS row), `tests/test_mvp_290_292_alert_content.py` (https case)
- `docs/CLINICAL-VALIDATION.md` 11.5 ("there is no SMS page yet") and 11.10 (the text), `docs/runbooks/crisis-escalation.md` (line 6 "Pages are email only", and `SMS_ENABLED` under "## Configuration")

**Real dependencies:** 13.14 and 13.15 (W3, held). 13.16 is lane order only. W2: none.
**Waits for the owner, not for the build:** a Twilio account under a BAA and the phone numbers of X-05. Until then `SMS_ENABLED=false`. Everything is tested with `httpx.MockTransport`; no real message is sent.

**Rulings to take**
1. **An SMS alone does not count as "reached"** (the brief says that mail or SMS counts). The page stays pending, the second tier is paged and the mail is retried. Why: the acknowledgement link is only in the mail, and the provider's 201 means "queued", not "delivered"; with the brief's rule a clinician with a broken mailbox would silently close the page, and 11.5 tells the clinician that a mail decides. Cost if wrong: an extra page to the on-call clinician.
2. Mail and SMS of one recipient go out at the same time (`asyncio.gather`), so the worst case of `handle_detection` does not grow. An SMS that fails, hangs or raises is counted, recorded and logged, and never changes the result of the mail or the detection. Cost: none.
3. **The SMS can never carry the page.** Pass `deliver_one` a `RenderedTemplate` with an empty subject and the compact text as body, not the rendered mail. `SMSChannel._deliver` raises for `crisis_alert` without a level of HIGH or CRITICAL and an 8-character hex reference, and for `crisis_update` and `crisis_escalation`; `send_notification` adds `template_type` to the metadata, so the `/sms` route is covered too.
   Why: today a crisis template through `/sms` sends subject and body, with the patient's name. Cost if wrong: a refused message instead of a leak.
4. Which pages: `kind == "crisis_page"` and `episode.max_level == CRITICAL`, re-pages included (each has its own page number). No SMS for HIGH, updates and the monitoring digest. Cost: at most four messages per clinician and episode level.
5. Strict refuses `SMS_ENABLED=true` with an `SMS_PROVIDER_URL` that is not https. Why: the account token is sent to it. Cost: none.
6. Remove `NONE_REPORTED` with its branch; the text is always `NOT_CLASSIFIED`.
7. One audit row per SMS attempt, `details["channel"] == "sms"`, from the same shared waiting budget. No row and no attempt when the claim says `already_delivered`.

**Traps**
- Do not issue an acknowledgement token for the SMS.
- `recipient_hash` stays the hash of the mail address; do not hash or log the phone number. `DeliveryResult.recipient` holds it: never log the result.
- Return values: `_send` must still return the mail's result, or tiers, `reached`, re-page rules and the latency metric change.
- `FakeNotifier.channel_registry` must be empty by default, or every existing test with a phone number sends more. Its `attempts` list then also gets phone numbers.
- `asyncio.gather(..., return_exceptions=True)`: raise the mail's exception again after both ended; let a cancel through.
- The text has 67 characters with an 8-character reference, all GSM-7. CRITICAL is the longest level.

**Tests to add:** SMS accepted and mail refused: page pending, second tier paged, one SMS in all over three sweeps; SMS hangs: the mail result and the time are unchanged; SMS disabled: no claim with `channel="sms"`; the body posted to the provider holds no name for a patient with consent; a re-page sends one more; a HIGH episode that rises to CRITICAL sends one.
**Hand-offs to tick:** `handoffs.md:375`; `:727`, `:732`, `:833` (`NONE_REPORTED`).
**Proof:** the new file, the notification suite, `tests/realinfra/notification-alert-delivery` (own process, Docker, at the barrier), `tests/bootstrap/test_mvp_036_alert_rules.py`, `tests/deploy/test_mvp_042_notification_env.py`.

---

## WS-13.18 (ready-with-addenda)

**Stale in the brief**
- A registered-channel miss already counts as failed (`ChannelNotConfigured`, 13.12). Only a pair **without a target** is still skipped silently; webhook is such a pair, because it has no target field.
- The stub block is longer than the brief says (it also fakes audit, service auth and permissions) and starts at the `try:` before the imports. After it goes, `Enum` is unused.
- The strict push test fails as written if push is checked after e-mail: the test sets no `EMAIL_*`, so `email_channel` is raised first. Check push first.
- The two hand-offs about `_EMAIL_PATTERN` and international domains are done by WS-13.F3 (the pattern accepts `xn--` top-level domains). Tick only.
- `test_channels.py` needs no change: `ChannelType.WEBHOOK` stays in the enum.

**Files:** `api.py`, `domain/service.py`, `main.py`, the new test. `tests/test_mvp_157_send_endpoints.py` for one new case (`["email", "webhook"]` is 400 and sends nothing).

**Real dependencies:** none but the lane (13.17, 13.16). W2: none.

**Rulings to take**
1. `_parse_channel_type` refuses `webhook` before anything is sent, with `Unsupported channel type: webhook`, and leaves it out of the list of valid types. Cost: none.
2. Count each missing target as failed, log it once without the recipient, and write no delivery record. When no pair has a target the answer stays as it is (`FAILED`, "No valid delivery targets found"). Why: `test_mvp_157_nothing_attempted_...` expects no record. Cost: a caller that asks for two channels and gives one address reads `partially_delivered`, still 202.
3. `PUSH_ENABLED=true`: strict refuses (own environment or the bare one, as for e-mail), otherwise one WARNING and no channel. Drop the push part of `_create_notification_service` and the unused fields of `main.PushConfig`. Keep `PushChannel`, `send_push` and the `/push` route, which answers 502. Why: D-12 puts push after the pilot, and three test files use them. Cost: some unused code.

**Traps**
- `api.py` is loaded by tests with `dependency_overrides[get_current_service]`: import the names at module level as today.
- `test_mvp_314_every_service_route_checks_a_permission` must still see `require_service_permission` on the four send routes.
- Do not touch the strict import guard of `consumers.py`: its fallback for a missing `solace_events` is tested on purpose.

**Hand-offs to tick:** `handoffs.md:850`, `:857`, `:862` (code half; the line in `docs/api/auth.md` belongs to `:963`).
**Proof:** the new file, the notification suite, `tests/bootstrap -k notification`, `tests/deploy/test_mvp_042_notification_env.py`.

---

## Work no task owns

- **WS-12.F4** (`handoffs.md:996`): the lexicon takes about 22 s of processor time at each service start. It has a hand-off and no brief. It belongs before the AWS instance is chosen (W5).
- A general purge of expired `crisis_alert_ack_tokens` rows (`handoffs.md:832`). One DELETE in the periodic sweep. [integrator] Goes into WS-13.F4 (level with acknowledge-by-id), which edits the same two repositories.
- `safety_user_risk_state` rows of users who stay away: one small row each, no purge. Harmless in the pilot; add it to retention (D-24) later.
- `orchestrator_service/src/infrastructure/clients.py` still has `trigger_escalation`, which now gets a 403 and pages nobody (`handoffs.md:851`). [integrator] Give it to WS-11.13 (W2, not started), which edits `clients.py`; `agents/safety_agent.py:209` has the second copy.
- An alert on the CRITICAL logs `safety_crisis_record_lost` and `safety_crisis_record_retry_full` (`handoffs.md:800`): [integrator] in 04.14.
- No open item names the SMS provider: the owner needs a Twilio account with a BAA before `SMS_ENABLED=true`. Add it to `OPEN-ITEMS.md` beside X-05. Not needed for the pilot, which pages by mail.

# Area: diagnosis


Read a section after its brief. Where they differ, this wins; a ledger Ruling wins over both. Every "Ruling" is a proposal until the controller ledgers it. `D` = `services/diagnosis_service`. Crisis texts are cited by index only. All eight are W5; none is W4.

**How it was checked.** Code read in `wt/w3final` (diagnosis up to 16.6), in the running worktrees `wt/ws167` (16.7) and `wt/ws1610` (16.10 and 16.11), and the briefs of 16.8, 16.9, 16.12, 16.13 and 16.14, which are not built. No test was run and no container started. The confidence numbers come from two short arithmetic scripts (`w45-ready/probe_diag.py`, `probe_diag2.py`: the pure extractor, differential, calibrator and advocate functions of `ws1610`, crisis screen stubbed). They are marked (probed); they do not replace a RED.

## Applies to all eight

- **Commands.** `export PYTHONPATH="$PWD:$PWD/src" ENVIRONMENT=test TELEMETRY_ENABLED=false`, then `.venv/bin/python -m pytest <path> -o "addopts=" -p no:logging -q`. Checkpoint: `docs/mvp/exec-state/tools/mvp_exec.py checkpoint "<task>:head"`.
- **The base moves.** 16.7 and 16.10 both rewrite `service.py`, `models.py` and more. Line numbers and quoted functions of the briefs are old: work from the joined tree.
- **No task needs AWS, a migration or an owner answer.** Slot 020 has the two review columns (built, on the branch).
- **The D-05 gate no longer blocks.** The plan asks for a clinical sign-off before the scoring changes. The owner moved it to after the controlled launch (X-04, X-15, 2026-12-23). Build on the briefs' defaults and record each rule as provisional (next line).
- **The record that R8 asks for has no owner task.** 16.19 writes it, as the last scoring task: a new `### 4.6` in `docs/CLINICAL-VALIDATION.md`, headed PROVISIONAL, with the rules of 16.15 to 16.19 and the open points listed under "Work no task owns". Do not touch section 11: `tests/clinical/test_ws12_f2_clinical_record.py` pins its text and its numbered questions. Until then each builder puts its rules under "For the clinician" in its report.
- **Two reviews per scoring task:** one clinical/crisis lens, one state lens (Redis merge, two turns at once).
- **Nothing here may lower a crisis.** `screen_risk`, `raise_for_symptoms`, `reported_risk_names` and `_risks_in_text` keep their behaviour. The rule symptom `self_harm` comes from the shared screen, not from a pattern (since 16.F2/16.4).
- **Regression for each:** `D/tests`; `tests/integration/test_diagnosis_vignette.py`; `tests/alignment`; `tests/contracts`; `tests/bootstrap/test_service_conformance.py -k diagnosis`; `tests/build/test_mvp_038_lint_gate.py`; `tests/build/test_import_roots.py`. The diagnosis suite has about 3000 cases: run it once per task, on the final code.

### Order

The plan's chain is lane order. What is real:

| Task | Really needs | Shares files only with |
|---|---|---|
| 16.15 | 16.7, 16.8, 16.9, 16.10 | 16.13, 16.14 (`service.py`) |
| 16.16, 16.17 | 16.10 (`symptom_extractor.py`) | nothing else |
| 16.18 | 16.15 (flag), 16.17 (file) | - |
| 16.19 | 16.8 (record), 16.15, 16.18 | - |
| 16.20 | 16.18 (both files), 16.10 | - |
| 16.21 | 16.8, 16.9, 16.13, 16.14 | 16.19 (`service.py`, `models.py`) |
| 16.22 | nothing | 16.14 (`evidence.py`) |

- **One run, two commits: 16.16 + 16.17** (same file, same reviewers). It can start [integrator] as soon as the review of 16.10 closes (on 2026-12-24 it is built, not held), beside 16.7 to 16.13. The brief of 16.14 lists `symptom_extractor.py`, but its edit is already in the code of `ws1610` (`risk_indicator_detected` logs `count` only, both failure lines log the type): tell 16.14's builder to leave the file alone.
- **16.15 beside that run.** Then 16.18, then 16.19. After 16.18, **16.20 beside 16.19** is possible (16.20 does not touch `service.py`). Then **16.21 + 16.22** as one run, two commits.
- Longest chain: 16.15, 16.18, 16.19, 16.21. Drop the DAG edges 16.15 to 16.16, 16.19 to 16.20, 16.20 to 16.21, 16.21 to 16.22; add 16.18 after 16.15.

## WS-16.15 (ready-with-addenda)

**Stale in the brief, and the correction**
- **The brief's first test fails on the code of 16.10.** Both turns send the same message. 16.10 then keeps the differential (`kept`) and `_determine_next_phase(..., kept=True)` never moves on. The pin is `test_mvp_124::test_mvp_124_small_talk_does_not_move_a_confident_session_on`. Turn 1 cannot move either, because the pace is two turns. Correction: a finding moves the session on **once**, at the first turn that the pace allows. Add `SessionState.finding_pending: bool = False`: set True when a turn generates a differential whose primary meets its criteria; set False when the phase advances. Gate: `primary is not None and primary.meets_minimum_criteria and finding_pending (or generated this turn) and turns_in_phase + 1 >= min_turns_per_phase`. Small talk can then use up one pending step and never a second one, and all four tests of the brief pass (by reading and (probed)).
- **`_calibrate_confidence` copies `HypothesisDTO` field by field, so the new flag is lost there.** Build the result with `h.model_copy(update={"confidence": ..., "confidence_interval": ...})`. 16.19 needs the same.
- `_determine_next_phase` is called **twice** per turn: in `_step4_synthesize` (for the reply) and in `_run_assessment_chain`. Give both the same arguments. The vignette replaces `_step4_synthesize` with a fake that returns only `differential`, `next_question`, `response` and `confidence`: take the primary from `step4_result["differential"].primary`, add no required key.
- Keep `safety_flags` as a keyword of `_determine_next_phase` with its CRISIS override: a second guard costs nothing.
- **Leaving the crisis watch.** The turn that finds the watch over starts from `phase_before_crisis` (`_begin`), but the counter still holds the turns spent in CRISIS, so it would advance at once. Put `turns_in_phase` into `_Began`: 0 when the watch is over, else the session's.
- Count in `_update_session`, under the lock: phase changed, then 0; else +1. A timed-out turn counts as a turn.
- **Residual rule.** Drop Adjustment Disorder when any generated hypothesis of the turn meets its criteria. Decide it before 16.19 withholds anything, or a withheld GAD would leave Adjustment as the primary.
- **Order before the cut.** The generator sorts by raw confidence and keeps `max_hypotheses` (5). Sort by `(meets_minimum_criteria, confidence)` there too, or a disorder that meets its criteria can fall out at place 6. Put the order and the residual rule in one function of `differential.py`, used by step 4 and by `generate_differential` (`/differential`).
- `phase_transition_threshold` gates nothing any more: remove the setting. `extra="ignore"` would hide a stale use, so change its three uses in tests.
- **The new setting has no row in `env-contract.yaml`** (R5 listed it, nobody added it). Add `DIAGNOSIS_SERVICE_MIN_TURNS_PER_PHASE` with `profiles: []`, `format: int`, `group: clinical`: registered, not set in compose, the code default applies. Then run `python -m deploy.env.render_env_example --write`; `tests/deploy/test_env_contract.py` compares the generated example file. Never open or edit an env file by hand. Bound the setting: `Field(default=2, ge=1, le=20)`.

**Files to declare:** the brief's list, plus `D/tests/test_mvp_124_working_set_differential.py`, `D/tests/test_mvp_123_sticky_crisis_phase.py`, `D/tests/test_ws16_f2_shared_screen.py`, `deploy/env/env-contract.yaml` and the generated env example.
**Pinned tests that break**
- `test_mvp_124`: the small-talk case (first turn now stays in RAPPORT). Rewrite it: one step at turn 2, none on later small talk, a new finding moves on again.
- `test_mvp_123`: `..._the_reply_is_that_of_the_final_phase` walks four phases without any hypothesis (threshold 0.4). Give its generator a hypothesis with `meets_minimum_criteria=True` and new symptoms, with `min_turns_per_phase=1`. `..._a_confident_turn_does_not_leave_the_watch` uses the threshold and calls `_determine_next_phase(CRISIS, 1.0)`.
- `test_ws16_f2:293` calls `_determine_next_phase(RAPPORT, 0.1, [...])`.

**Real dependencies:** 16.7 (merge functions), 16.8 and 16.9 (`_session_to_dict` inside the encrypted envelope), 16.10 (`kept`, working set). 16.13 and 16.14 share `service.py` only. WS-12.3 is in.
**Rulings**
1. A finding moves the session on once; repeated or small-talk turns never do again - keeps the reviewed ruling of 16.10 and passes the brief's test - cost if wrong: a session waits in its phase until something new is said.
2. Both required symptoms of a disorder must be present, as in the brief, although DSM-5 asks for one of the two for major depression - fail closed; on the clinician's list - cost if wrong: such a session does not advance.
3. Two workers' copies are merged to the slower pace: same phase, then the smaller `turns_in_phase`, else 0; `finding_pending` only if both have it - cost if wrong: one turn more in a phase.

**Open hand-offs:** none by this id. Check that the controller's join of 16.7 and 16.10 stored `differential_symptoms` in Redis (hand-off of 16.10); without it `kept` is wrong after a reload.
**Traps:** a blob of an older version lacks the new keys: read them with `.get`. The orchestrator ends the provider session at phase `closure` (11.10), so a phase that runs away ends sessions early. The user-facing effect is only the diagnosis service's own reply text, which 11.10 does not show.
**Tests to add:** the counter and the pending flag survive a store round trip on a second worker; no advance on the first turn after a crisis watch; a 6th hypothesis that meets criteria is kept; the flag survives calibration.
**Proof:** new file, `D/tests`, vignette, `tests/alignment`, `tests/deploy/test_env_contract.py`, `tests/deploy/test_mvp_042_notification_env.py`. No Docker.

## WS-16.16 (ready-with-addenda; can start on the held 16.10)

**Stale in the brief, and the correction**
- There are 37 entries today, not 40 (40 after 16.18). All 14 cases and the mania case of the brief pass with the listed stems (probed).
- **More truncated stems, not in the brief's list:** `abandonment_fear` (`afraid.+leav`, `terrified.+abandon`: "leaving", "abandoned" do not match); `vomit`; `fidget`, `squirm`, `daydream`, `ritual`, `binge`, `outbursts`, `headache`, `nightmares` (one form only); in `_build_risk_patterns` `hallucin`, so that "hallucinations" gives no `psychotic_features` today. Fix them all.
- **`hyper` in `elevated_mood` must stay as it is.** With `\w*`, "hyperactive" would give elevated mood and a bipolar hypothesis.
- Do not put `\w*` everywhere: `compuls\w*` takes "compulsory" (probed). Use `compulsi\w*`, `restrict(?:s|ed|ing)?`, `purg(?:e|es|ed|ing)`, `crav(?:e|es|ed|ing|ings)`; `\w*` for the rest.
- **Curly apostrophes hide symptoms.** Phones type them by default; with U+2019 every "can't ..." pattern fails (probed: two symptoms, none found). In `_extract_symptoms`, before matching: `text.lower().replace("\u2019", "'")`. The crisis screen normalises its own copy and is not touched.
- **"anxiety" and "depression" give no symptom at all** (probed: "my depression and my anxiety"). Same defect class: add `anxiety` to `anxiety`, `depression` to `depressed_mood`.

**Files to declare:** the brief's two.
**Pinned tests:** none expected to break. Look at `test_mvp_049` `MANY_SYMPTOMS` (exactly 10, the limit) and at `CALM` texts in `test_mvp_046`, `049`, `121`, `123` and `ws16_f2` that must stay without symptoms.
**Real dependencies:** 16.10 only.
**Rulings**
1. Recall before precision, also for hyperbole ("starving" before dinner gives `food_restriction`) - these symptoms page nobody and show nothing to the user - cost if wrong: a weaker hypothesis.
2. The two nouns and the curly apostrophe belong to this task - MVP-050 is "key symptoms are hidden" - cost if wrong: three small changes to revert.

**Trap (safety).** The extractor asks the LLM only when fewer than two symptoms were found, and that call is also the service's second look for a crisis the lexicon misses (layer 3). More matches mean fewer such calls. Accepted: the orchestrator's classifier reads every ordinary turn. Say it in the report.
**Hand-offs:** none.
**Proof:** new file, `D/tests` (with the `clinical` phrase-set case of `test_mvp_049`), `tests/alignment`. The brief's `tests/clinical` run proves nothing here (it does not import the extractor); skip it. No Docker.

## WS-16.17 (ready-with-addenda; same run as 16.16)

**Stale in the brief, and the correction**
- **No symptom has the category `risk_behaviors` any more**, and `self_harm` has no pattern: it comes from the shared screen, always SEVERE. Drop that exception. The brief's tests 1 and 5 (self-harm) are green before the change: keep them as guards, with texts from `load_phrase_set()` by index, and do not call them RED. The RED is purging, the clause test and the two negated moods.
- **Negation is a wording trap.** Look only inside the clause of the match, at the three tokens before it, and:
  - do not count `never` when `so`, `this`, `such`, `more` or `as` follows it before the match ("never been so sad" is strong distress, not a denial);
  - do not count `not` before `only` or `just`;
  - patterns that begin with a negation themselves ("can't sleep", "no interest", "not eating") are judged by the tokens before the whole match, so they stay.
- **Skip the match, not the symptom.** Use `finditer` over all patterns of an entry and take the first match that is not negated, so "I'm not sad, I'm depressed" still gives `depressed_mood`. Pass that match's span to `_detect_severity`, and count only matches that are not negated in `_calculate_confidence`.
- Clauses: `[.;,!?]`, newline and the word `but`.
- Depends on the apostrophe folding of 16.16 ("don't", "isn't").
- A known symptom keeps the higher severity over the session (`restate`, 16.10). A milder clause later lowers nothing. Do not change that.

**Files to declare:** the brief's two.
**Pinned tests:** `test_batch_5_1.py::test_severity_detection_severe` and `_mild`, `test_edge_cases.py::test_multiple_severity_indicators` stay green (one clause each).
**Real dependencies:** 16.16.
**Rulings**
1. A negated mood word is no symptom, but it never touches the crisis screen, which reads the whole message by itself - cost if wrong: one missing symptom, no missing page.
2. In doubt the match counts (a negation in another clause, or more than three tokens away) - cost if wrong: one symptom too many.
3. A weakening word lowers a MODERATE or milder base, as in the brief - cost if wrong: a milder severity on the session.

**Effect on 16.15 (probed):** in the intensifier message only the two named moods stay SEVERE. GAD keeps meeting its criteria and stays at 0.36, so that test still passes.
**Tests to add:** the four wording traps above; a crisis phrase (by index) with a negation before it still raises the turn.
**Hand-offs:** none.
**Proof:** new file, `D/tests`. No Docker.

## WS-16.18 (ready-with-addenda)

**Stale in the brief, and the correction**
- **The LLM test proves nothing on the code of 16.10.** Neither item has `criteria_met`, so both are dropped already and the test is green before the change. Give both `"criteria_met": ["anxiety"]` and also assert that "Social Anxiety Disorder" is there.
- The other three tests hold with the rule as written (probed): panic 0.95 against GAD 0.51; two of five MDD criteria 0.32 (just above the 0.30 cut, so `next(...)` finds it); 0.475 against 0.95 with elevated mood.
- **`fear`, `panic` and `psychomotor` read words that already count** (`anxiety`, `restlessness`, `hyperactivity`). "I'm scared" becomes two symptoms, and the LLM, the second look for a missed crisis, is no longer asked. Leave these three keys out of the `len(result.symptoms) < 2` count. Test: "I'm scared" still asks the LLM.
- Append the three keys at the **end** of the dict, or they push others out of the limit of 10.
- **Duration is not a minimum for every disorder.** `3_months` of adjustment disorder is the time from the stressor to the onset; `12_months` of the two substance disorders is the window in which the criteria occur. A short duration must not weaken these three: skip them.
- What to compare: `SymptomDTO.duration` is text such as "for 3 weeks" (16.10; digits only). Take the longest stated duration among the met symptoms. None stated, or not readable, then no adjustment. `ongoing` and `pervasive` have no number, then no adjustment. Parse `N_weeks` and the text with one function.
- Read severity and code of an LLM item through closed checks: severity with a case-insensitive lookup in `SeverityLevel`, else MODERATE; code trimmed and upper-cased, then the pattern `^F\d{2}(\.\d{1,2})?$`. **Leave `icd11_code` empty for LLM items:** the prompt does not ask for it and nothing can check it.
- LLM hypotheses keep `meets_minimum_criteria=False`, so they rank after every rule hypothesis that meets its criteria. That closes the harmful part of the 16.10 hand-off (an LLM hypothesis has an empty `criteria_missing`, so its calibration is too high).

**Files to declare:** the brief's list, plus `D/tests/test_mvp_124_working_set_differential.py` (its LLM items use the code `X1`; use a valid one such as `F99`).
**Pinned tests:** `test_edge_cases.py::TestDifferentialGeneratorEdgeCases`, `test_batch_5_1.py::TestDifferentialGenerator` and `test_rev30_reconcile.py` stay green by calculation; run them first.
**Real dependencies:** 16.15 (the flag), 16.17 (file), 16.10 (duration, criteria check).
**Rulings**
1. A disorder below its minimum number of criteria is scaled down, never removed by this rule - the 0.30 cut decides - cost if wrong: a weak hypothesis stays visible to the clinician.
2. Duration does not weaken adjustment and substance disorders - see above; on the clinician's list - cost if wrong: three names in one set.
3. Exclusions without an extractable symptom are ignored, as in the brief (`psychotic` has none) - cost if wrong: known limit, in the record of 4.6.
4. Codes such as `F32.A` are refused - fail closed on model text - cost if wrong: one LLM hypothesis less.

**Hand-offs:** from 16.10 (`criteria_missing` of LLM hypotheses): answered by the order; tick it with that note.
**Tests to add:** a short duration weakens MDD, none stated does not; adjustment disorder is not weakened by "for 2 weeks"; all criteria names of the DSM table have a pattern or are `self_harm` (true (probed)).
**Proof:** new file, `D/tests`, `tests/alignment`. No Docker.

## WS-16.19 (ready-with-addenda; Docker for the record)

**This changes what the service answers most.** With the tier rule and today's base rates nearly everything is LOW or ESCALATE (probed, after 16.18): rich depression 0.46, PTSD 0.38, GAD 0.31, panic 0.41; mania with three criteria 0.20, alcohol use 0.20 and any single symptom are withheld. That is the brief's rule and the table of 4.5. It is safe (D-30: no label reaches the user), but the record must say it, and no builder may tune weights to make it look better.

**Stale in the brief, and the correction**
- **A withheld result would leave no trace.** 16.8 writes no record and no event without a primary, and `diagnosis_sessions` has no review column. So a session in which everything was ESCALATE would never be seen for review. Correction: when the session has symptoms and a hypothesis was withheld, but there is no primary, `end_session` still writes a record: `primary_diagnosis="undetermined"` (NOT NULL), no codes, no name of a withheld hypothesis, `confidence` = the highest withheld value, `confidence_level="escalate"`, `requires_clinical_review=True`, `symptom_summary` as usual. The event has `primary_hypothesis=None` and `requires_clinical_review=True`; analytics handles None (read). A session without symptoms still writes neither (16.10).
- **Withheld hypotheses still leave through the reasoning chain.** `reasoning_chain[1].details["hypotheses"]` (step 2) goes back to the caller and into the session blob. After step 4, keep only the kept ids in step 2's details. Step 3 leaks too: its `challenges` and `alternatives` are flat lists over all hypotheses and name disorders by category ("rather than MDD"). Let `_step3_challenge` return them per hypothesis as well, and store only those of the kept ones, also in `per_hypothesis_adjustments`.
- `HypothesisGeneratedEvent` goes only to the in-process log. Dispatch it after step 4, for the kept ones.
- **An old diagnosis would survive a withheld one.** 16.10 replaces `session.differential` only when the new one has a primary. Add `AssessmentResult.withheld: int = 0`; in `_update_session` also replace when `withheld > 0`, so the session then has no primary.
- **The level must fit the final value.** The calibrator sets its level before the advocate's adjustment (down to -0.30). Take the lower of the calibrator's level and the level of the final value. The boundaries are in `ConfidenceCalibrator._determine_confidence_level`: move them to a module function `confidence_tier(value)` that both use (the brief's fake calibrator has no such method).
- **Without the 0.1 floor the value can be negative** (probed: -0.05). Clamp at 0. `model_copy` does not validate, so nothing else would catch it.
- Without a primary, `confidence_score` is 0.5 today. That is wrong for a turn whose findings were withheld: return the highest withheld value. Keep 0.5 when nothing was generated (pinned in `test_mvp_123`).
- `SessionState.requires_clinical_review`: compute it anew whenever a turn's differential is adopted (withheld > 0, or primary LOW). A kept differential keeps it.
- Unknown means True (hand-off of 16.2 to 16.8): a blob without the key reads as True when it has a differential; a merge of two workers' copies takes `or`.
- The brief's third test calls `list_user_records(uid)[0]` on the in-memory repository: 16.8 changes its fixture to `save_completed_session`; it still works.

**Files to declare:** the brief's list, plus `D/src/domain/confidence.py`, `D/src/domain/entities.py` only if 16.8 left the two fields out, `docs/CLINICAL-VALIDATION.md` (4.6, and one line under the table of 4.5), one case in `tests/realinfra/diagnosis-service/` (new file `test_mvp_130_withheld_record_pg.py`).
**Pinned tests:** `test_rev30_reconcile.py` stays green, narrowly: its control turn ends at about 0.34 (calculated). `test_confidence_thresholds.py`, `tests/alignment/test_clinical_alignment.py` (boundaries unchanged). `test_mvp_124` compares differentials: expect changes where a low hypothesis was visible. `tests/integration/test_diagnosis_vignette.py::TestSessionMessagesPersistence`.
**Real dependencies:** 16.8 (hard: record, event, `save_completed_session`), 16.18, 16.15, 16.2 (on the branch).
**Rulings**
1. A withheld session leaves an "undetermined" record with the review flag - the documented rule is "escalate", and silence would lose it - cost if wrong: one row and one event.
2. Tier by the final value, never above the calibrator's - fail closed - cost if wrong: more reviews.
3. Withheld hypotheses also stay out of the reasoning chain and the summary - "not returned or recorded" - cost if wrong: less detail for debugging.

**Hand-offs:** 16.2's "when the need for review is unknown, write true": applied to the session flag here.
**Tests to add:** the undetermined record on real Postgres with its outbox row; a withheld name appears nowhere in the response JSON or the blob; a strong finding followed by a withheld one leaves no old primary; negative values.
**Proof (Docker):** new files, `D/tests`, `tests/realinfra/diagnosis-service` with `SOLACE_REQUIRE_REALINFRA=1`, `tests/alignment`, `tests/clinical/test_ws12_f2_clinical_record.py` (the document), `tests/integration/test_event_flow.py`.

## WS-16.20 (ready-with-addenda)

Raise it to a safety-critical review and to Opus: this parser is how a crisis reported by the LLM is read.

**Stale in the brief, and the correction**
- **`parse_llm_json(text) -> dict | None` with "the outermost braces" loses a bare list.** `[{"name": ...}]` would become one object. `test_mvp_049::..._a_bare_list_of_the_llm_is_read_too` pins it. Return `dict | list | None`: remove a fence, try the whole text, then the outermost `{...}`.
- **The risk must never depend on the parser.** Keep the order: risk names of every item first (`_risks_of`), then validation. On every failure run `_risks_in_text(response)`. New: run it **also when the text was not plain JSON** (a fence or prose was removed) and add its names; that is what such an answer gets today.
- Items may be plain strings (`"symptoms": ["fatigue", ...]`): `item.get` fails on them today. Validate each item in its own `try`.
- Already done, only tick: both `error=str(e)` lines in `differential.py` log the type (since 16.4).
- **Reasons:** a failed call stays `llm_unavailable`; an answer that cannot be used is `llm_bad_response`; the same reason, once, when any item was skipped as invalid (what it said is lost). An item below the confidence limit or already known is no failure.
- `llm_symptom_parse_failed` becomes a WARNING. `_BadLLM` in `test_ws16_f2` now gives `llm_symptom_item_skipped` instead.
- **Closed list of symptom names (hand-off of 16.F2).** Accept the pattern keys, the names of `SYMPTOM_RISK_CATEGORIES`, and a fixed set for what no pattern covers: `rumination`, `dissociation`, `hallucinations`, `disorganization`, `aggression`, `emotional_flatness`, `interpersonal_conflict`. Build the set once in `__init__`: tests empty `_symptom_patterns` later. Give the list in the prompt. A free name of up to four words can quote the user today and reaches the blob, the event log and the orchestrator.
- **Risk as a closed field (hand-off of 16.4).** `generate()` has no answer schema, so do it in the prompt and in validation: a top-level `"risks"` list with only the seven names, `[]` if none. A value outside the list is `llm_bad_response`, and is still read by `reported_risk_names`. A missing field is not a failure (all current fakes lack it): log it. **Keep reading the names of the items as well:** nothing may be read less than today.
- LLM hypotheses: per-item validation; confidence outside 0..1, NaN or non-numeric drops the item only.

**Files to declare:** the brief's list, plus `D/tests/test_mvp_049_symptom_and_llm_risk.py`, `D/tests/test_ws16_f2_shared_screen.py`, `D/tests/test_mvp_124_working_set_differential.py`.
**Pinned tests that break**
- `test_mvp_049`: `UNPARSED` expects `["llm_unavailable"]` for all 15 answers. New: `[]` for `fenced`, `leading-sentence`, `spaced`, `free-form`, `other-key`; `llm_bad_response` for the rest. The level, layer, phase and flag assertions stay word for word. Same for `..._only_a_name_of_an_unparsed_answer_counts` (first item now parses, `[]`), `..._an_item_without_a_usable_name_is_degraded`, and the four non-provider rows of `FAILURES` in three tests.
- `test_ws16_f2:722` (event name). `dissociation` in `_NamingLLM` stays valid.
- `test_mvp_124`: `synthetic_complaint` and `synthetic_other` are off the list; use `rumination` and `dissociation`.

**Real dependencies:** 16.18 (both files), 16.10 (`named_again`, criteria check), 16.4 (on the branch).
**Rulings**
1. The closed `risks` field is an extra source, not a replacement (D-05: nothing lowers) - cost if wrong: one prompt line.
2. A name off the list is dropped and visible as `llm_bad_response` - free text may quote the user - cost if wrong: a new symptom word is lost until it is listed.
3. The list of extra names is code, frozen like the word lists of `risk.py`.

**Trap:** `max_tokens=500`; the longer prompt answer must still fit, a cut answer is a bad response. Never log the response, a name or a value; counts only.
**Hand-offs addressed to it:** `handoffs.md` 638 and 876: both answered here. The consumer needs no change: no code reads `llm_unavailable` of diagnosis by name.
**Proof:** new file, `D/tests`. No Docker.

## WS-16.21 (ready-with-addenda)

**Stale in the brief, and the correction**
- **MVP-251 is already fixed** (16.3: `_load_session` reads outside the lock, with a loop for deletions). `test_mvp_251_one_slow_read...` is green before the change: keep it as a guard. The RED is the history, the numbering, the bounds and the greeting.
- **An LRU must not lose a crisis.** After 16.7 a failed store write leaves the turn only in memory. Evict only a session whose last write succeeded: add `SessionState.unstored: bool = field(default=False, compare=False)`, never serialised, set from the result of `_persist_session`. Sessions that cannot be evicted may exceed the limit; log the count at ERROR. Never evict into `removed=True`: that flag means ended or erased and blocks the write of a running turn.
- Move a session to the end of the LRU in `_load_session`. Evict only in `start_session` and on hydration, under the lock. A running turn must find its session again in `_update_session`; at 1024 that is safe, but a test with a limit of 1 needs a session that is not in use. Setting: `Field(default=1024, ge=1)`.
- Without a session store (dev, tests) an evicted session is lost. Do not evict then; strict always has Redis.
- **The Redis counter is not durable:** its key expires with the session TTL (24 h). Number = `max(store count, session_number of the user's newest Postgres row, count in memory) + 1`, with `list_user_sessions(user_id, limit=1)`. Each read is bounded by `STORE_WAIT_SECONDS`, and a failed one is logged and ignored: starting a session never fails because of a number.
- **The greeting still claims a memory it does not have:** nothing is loaded even when the previous session is found. Text: "Welcome back. How have you been since we last spoke?". `loaded_context` True only when the row exists and `row.user_id` is the caller (use `get_session`, compare the owner in code too, RLS or not).
- **History.** The persisted entry wins for the same `session_id`. Give both kinds the same keys (`session_id`, `date`, `symptom_count`, `primary_diagnosis`, `confidence`; `phase` if known). Newest first; today the in-process list is oldest first. Ask the repository for `limit` rows. In-process entries whose session wrote no record (no symptoms) stay in the list.
- A repository error is a 503 also when in-process entries exist: half a history looks complete.
- 16.13 adds a tombstone and `_forget_in_memory`: the new containers must be cleared there too. 16.14 changes `/history` (audit, `authorize_subject`): the 503 mapping goes around the domain call only.
- The new setting has no env row: add `DIAGNOSIS_SERVICE_MAX_CACHED_SESSIONS` as in 16.15 and run the renderer.

**Files to declare:** the brief's list, plus `deploy/env/env-contract.yaml` and the generated env example.
**Pinned tests:** the two of the brief (`test_batch_5_1.py:332`, `test_edge_cases.py:529`). `test_mvp_046` compares the three containers with plain dicts (an `OrderedDict` is equal) and expects them empty after an erasure. `test_api_integration.py:152` (`loaded_context`) uses a mock.
**Real dependencies:** 16.8 (`get_session`, `list_user_sessions` with a real row), 16.9, 16.13, 16.14; 16.19 shares `service.py`. Not 16.20.
**Rulings**
1. A session whose write failed is never evicted - it may hold the only copy of a crisis watch - cost if wrong: memory during a long Redis outage.
2. 503 rather than a partial history - honest failure - cost if wrong: no history while Postgres is down.
3. Two sessions started at the same moment may get the same number - it is only a greeting - cost if wrong: cosmetic.

**Hand-offs:** none by this id.
**Tests to add:** an unstored crisis session survives the limit; an evicted session comes back from Redis; a foreign `previous_session_id` is not remembered; a Redis error at the start still starts.
**Proof:** new file, `D/tests`, `tests/integration/test_diagnosis_vignette.py`, `tests/deploy/test_env_contract.py`. One case for the numbering in `tests/realinfra/diagnosis-service` if a container slot is free anyway; not required.

## WS-16.22 (ready; same run as 16.21)

**Checked:** no module in `D/src` and no other service imports the four files; `tests/alignment/test_clinical_alignment.py` and the scoring suites do, and may.
**Corrections**
- The brief's scan misses `from . import severity` and `from ..domain import evidence` (the module name is in `node.names`). Check those names as well when `node.module` is None or ends in `domain`, and plain `import` statements.
- `severity.py` starts with the citations that `docs/CLINICAL-VALIDATION.md` (1.1 to 1.3) links to: put the label first and keep the rest of the docstring.
- Do not say in the label where severity comes from in more detail than the brief: 16.18 also reads it from LLM items.
- 16.14 edits a log line in `evidence.py`; land after it, or rebase one line.

**Files to declare:** the brief's five. **Pinned tests:** none.
**Real dependencies:** none.
**Ruling:** label only, no deletion - the scoring tests keep the instruments correct for a later intake - cost if wrong: about 1700 lines of unused code stay.
**Hand-offs:** R9 (the two docs still list the PHQ-9 and GAD-7 routes, `docs/SYSTEM-DESIGN-SUMMARY.md:613-614`) goes to WS-03.15; its brief does not name these lines. Send it a hand-off.
**Proof:** new file, `D/tests` once with 16.21, `tests/alignment`. No Docker. Haiku can do it.

## Work no task owns

- **Nobody reads `requires_clinical_review`.** It is written to the record and sent in `diagnosis.completed`, but no service lists such records and no clinician is told. After 16.19 almost every session has the flag. Record it as a known limit of the pilot (it is no crisis path) and take a review list into the work after the launch.
- **For the clinician (section 4.6, D-05 after the launch):** both core symptoms needed for major depression; the 0.30 cut with these base rates withholds mania and alcohol use; the base-rate table uses the keys `bipolar_disorder` and `ocd`, which match none of the generator's names, so these disorders get the default 0.05; the advocate's penalty is linear in missing criteria; severity words from any clause; durations only in digits.
- R8, the clinical record of 16.4 and 16.6 for diagnosis, is still only a request; 16.19 can add the two lines to 4.6.
- `/differential` takes symptoms from the caller and never screens them (noted in W2). Nothing in W5 changes that; the orchestrator does not call it.
- `deploy/env/env-contract.yaml` still says 10000 ms for `DIAGNOSIS_SERVICE_MAX_REASONING_TIME_MS`; the code has 6000. 16.15 edits the file: correct the note there.
- No real-LLM check exists for any prompt of this service. It waits for AWS (Bedrock); all eight tasks are proven with fakes.

# Area: therapy


Read a section after its brief. Where they differ, this wins; a ledger Ruling wins over both. Every "Ruling" is a proposal until the controller ledgers it. `T` = `services/therapy_service`.

## Applies to all five
- **The base is not there yet.** `wt/w3final` holds W2 therapy only up to 15.7/15.8/15.12. WS-15.9 is in `wt/ws159` and `exec-state/pending/WS-15.9.patch` (in progress). WS-15.10, 15.11 and all of W3 (15.13 to 15.16, 15.23) are not built. All five edit `domain/service.py` (or what it calls): build them on the landed 15.9, 15.10, 15.11 code and re-read the quoted functions first.
- Commands: `export PYTHONPATH="$PWD:$PWD/src" ENVIRONMENT=test TELEMETRY_ENABLED=false; .venv/bin/python -m pytest <path> -o "addopts=" -p no:logging -q`. Checkpoint: `docs/mvp/exec-state/tools/mvp_exec.py checkpoint "<task>:head"`.
- Regression for each: `T/tests`; `tests/contracts`; `tests/integration/test_therapy_flow.py`; `tests/bootstrap/test_service_conformance.py -k therapy`; `tests/build/test_mvp_038_lint_gate.py`; `tests/build/test_import_roots.py`; `tests/integration/test_phi_encryption_activation.py`. Take a baseline first: the WS-15.9 report names `test_danger_to_others_is_flagged` as already failing on its stack.
- No migration, AWS, env variable or owner answer is needed. No open hand-off line beyond those named below.
- Crisis text in tests: `solace_clinical.phrases.load_phrase_set().positive[i].text`, index in the test, never the text.

## WS-15.17 (ready-with-addenda)
**Stale in the brief**
- **`test_mvp_203_at_risk_session_never_gets_exposure` passes today, so it is no RED.** Since WS-15.7, with no LLM an at-risk turn gets the safety check-in and `technique_applied` is None. Give the orchestrator a fake LLM (`is_available = True`, async `generate` returns a fixed text), or assert on `_select_technique`. With the fake, recency makes exposure come up within the 6 turns. Add the same case for each of the five flags with `current_risk` NONE.
- `_select_technique` no longer sits in `_select_and_apply_technique`; it is `TherapyOrchestrator._select_technique`, which passes `"contraindications": []`.
- Use `self._is_at_risk(session)` (reads the cached session too, unknown risk counts as HIGH), OR any of the flags `suicidal_ideation, suicide_plan, self_harm, overdose, means_access` in `session.safety_flags` (these are real `CATEGORIES` codes).
- `_stage1_clinical_filter` matches by substring (`depression`, `anxiety`, `stress`, `trauma`). "Major depressive disorder", "PTSD", "panic disorder", "phobia", "OCD" match nothing and so lose exposure. That is fail closed; keep it.
- Keep the MINDFULNESS-modality branch and the trauma-dissociation skip.

**Files:** brief's two, the new test, plus `docs/CLINICAL-VALIDATION.md` (the D-05 rule line for the clinician).
**Pinned tests:** none break (`test_technique_selector.py` has no case that needs exposure for a non-anxiety diagnosis). The brief's "update expectations" is not needed.
**Real dependencies:** WS-15.9 (same file). Nothing else. Unblocks the therapy half of WS-12.13 (R-12-8).
**Rulings**
1. Contraindicate at ELEVATED or above (D-05), not only HIGH/CRITICAL as R-12-8 says - more protective - cost if wrong: less exposure work.
2. `high_suicide_risk` is applied also when `enable_strict_contraindications` is off - an env setting must not allow exposure at risk - cost if wrong: one condition.
3. If a matched diagnosis leaves no technique in the plan's modality (e.g. depression with SFBT or MI), fall back to the same-modality non-exposure set - comfort only, exposure stays out - cost if wrong: a less fitting technique.
4. The stored session risk decides, not the D-06 watch window - D-05 says session risk - cost if wrong: exposure stays off for the rest of the session.

**Hand-offs:** "exposure rule that also covers unspecified" (from 15.12): met by the filter; tick it. "therapy_techniques stores no category" (from 15.8): no action, the selector reads its own in-memory library; re-note for the library owner.
**Traps:** the `no_clinical_candidates` warning logs the diagnosis (15.15 removes it; if 15.15 is not in, drop `diagnosis=` here). Homework already assigned before the risk rose is not withdrawn, and the LLM can still suggest exposure by itself: put both in the report.
**Proof:** new file, `test_technique_selector.py`, therapy suite. No Docker.

## WS-15.18 (ready-with-addenda)
**Stale in the brief**
- **`TreatmentPlanner.record_session_completion` cannot work.** The planner keys `_plans` by its own id; the stored and cached plan has the requested id (`_entity_from_planner`). It answers "Plan not found", and after a restart it has nothing. Instead: in `end_session`, after `_remove_session` succeeded, read `unit_of_work.treatment_plans.get(session.treatment_plan_id)`, check the owner, call `entity.record_session(session.skills_practiced)` (exists on `TreatmentPlanEntity`), save, refresh the cached DTO. Skip when `_erased_since(user, started_at)`. A failure is logged by type and does not fail the end (no double count on a retry).
- `_entity_from_dto` and `_create_mock_treatment_plan` must carry `stepped_care_level`, or `_store_missing_plan` writes 2 over 4. `_treatment_plan_to_dto` also serves stored entities: `referral_required = stepped_care_level == 4`, so it survives a restart without a column.
- The `create_plan` call sits in `start_session`, which 15.14 rewrites (plan id taken).

**Hand-off addressed to it (from 15.12, not in the brief): severity must not be invented.**
- `TreatmentPlanDTO.severity: SeverityLevel | None = None`; `TreatmentPlanEntity.severity` optional. When the caller stated none, pass MODERATE to the planner for care intensity only, and store/return no severity: the column is NOT NULL, so write `"unspecified"` and read it back as None (`postgres_repository.py`, the save at `plan.severity.value` and `_row_to_entity`). No migration.
- `technique_selector.py` uses `severity.value` in the no-candidates warning: it must accept None.
- The planner-off path (`_create_mock_treatment_plan`) uses the caller's severity, `phq9_score` and modality.
- Validate `context["phq9_score"]`: int 0..27, not bool, else `ValueError` (400) with no value in the message. Today a string is a TypeError (500) and 100 is accepted. Use `SeverityLevel.from_string` for severity text.
- Drop `diagnosis=` and `user_id=` from `treatment_plan_created` in `treatment_planner.py` if still there (the 15.15 readiness list omits this file).

**Files:** brief's four, plus `infrastructure/postgres_repository.py`, `domain/entities.py`, `domain/technique_selector.py`, the new test, one real-PG case (`tests/realinfra/therapy-service/test_mvp_204_plan_roundtrip_pg.py`: None severity, level 4, counters), `docs/KNOWN-LIMITATIONS.md`.
**Pinned tests:** none expected (`test_response_generator.py`/`test_schemas.py` build the DTO with severity). Check 15.9's `test_mvp_190_durable_plans_and_risk.py` if it compares whole plans.
**Real dependencies:** 15.9, 15.14 (same function). 15.17 is lane only.
**Rulings**
1. PHQ-9 >= 20 OR stated SEVERE gives level 4 and referral; in general the higher of the PHQ-9 and stated-severity levels wins (today PHQ-9 3 with SEVERE gives Wellness) - D-05, fail closed - cost if wrong: one referral sentence too many.
2. With neither stated, level stays 2 and referral False; severity is None, modality stays CBT (only severity is marked) - the hand-off allows optional severity - cost if wrong: an intensity default reads as assessment.
3. Deterioration checks stay unwired until an instrument intake exists (ledger it, D-05).

**Traps:** increment only on a real end. The orchestrator never calls `/end`, and sends `context={}` and drops `initial_message`: in the pilot chat nobody sees the referral and counters do not move. Write that as a known limitation.
**Proof (Docker for the one case):** new files, therapy suite, `tests/realinfra/therapy-service`.

## WS-15.19 (ready-with-addenda)
**Stale in the brief**
- `end_session` in 15.9 already stores `skills_practiced` and `agenda_items`. Only recording is left.
- **Appending replies changes phase rules.** `_maybe_transition_phase` (>= 6 messages) and `validate_transition` (>= 4, > 10) would count replies and halve the user turns needed. Count only `role == "user"` in all three. `calculate_engagement_score`: the user/total ratio drops to 0.5; give the 0.3 when there is any user message.
- **Recording the agenda loosens OPENING to WORKING** (`agenda_set` would now always count, also at ELEVATED). Remove that criterion; it never applied before.

**Where to record:** `start_session`: `session.agenda_items = list(suggested_agenda)` before the persist. `process_message`: append the final reply (after `with_resources`/check-in) before the last `_persist_session`; in `_handle_crisis` append when `session is not None`, before the persist. Skill: `update_state(session_id, {"skills_practiced": technique.name})` where `techniques_used` is recorded.
**Files:** `domain/service.py`, `domain/session_manager.py` (not in the brief), the new test.
**Pinned tests that break**
- `test_mvp_192_crisis_during_removal.py` (`session.messages[-1]["content"] == message`) and `test_mvp_192_failed_removals.py` `_assert_live` (`stored.messages[-1]`): becomes `[-2]`.
- `test_mvp_195_shared_lexicon_screen.py::test_mvp_195_a_turn_without_a_treatment_plan_is_still_stored`: `len == 1` becomes 2 for the elevated case, 1 for normal.
- Keep `test_mvp_201...` (`messages == []` for a refused call) as is.
**Real dependencies:** 15.9, 15.10, the D-06 watch window task (ledger 2026-12-24 08:34, also called "WS-15.F1", not in the tracker, not built: if it counts user turns from `messages`, count by role). 15.16 is soft (50-message trim now means 25 turns; its encryption covers the replies). 15.18 is lane only.
**Rulings:** 1. Phase rules count user messages only - no behaviour change from recording - cost if wrong: one filter. 2. The agenda is recorded but is no phase criterion - cost if wrong: the session moves to WORKING later.
**Traps:** the brief's second test holds a literal crisis text: use a phrase index. `skills_practiced` is a plaintext column and travels in `SessionEndedEvent` (technique names only; it was always empty until now). After the first technique, WORKING to CLOSING has two criteria at once; the 900 s trigger still gates it.
**Proof:** new file, therapy suite, `tests/contracts`. No Docker.

## WS-15.20 (ready-with-addenda)
**Stale in the brief**
- **"MAX+1" alone repeats numbers.** A row exists only after `/end`, which the orchestrator never calls. Use `max(db next, Redis get_session_count+1, in-process count+1)`; `create_session(session_number=n)` also sets `_user_session_counts[user_id] = n`. Guard stores without `get_session_count`.
- **A bare integer version check drops a safety rule of 15.9.** `_load_session` merges stored risk and flags even when the stored version is not newer, because a re-created key starts versions again. So write the version key as `"<version>:<random write stamp>"`; the repository remembers, bounded, the stamp it last saved or loaded per session; skip the blob only when version AND stamp match. `get_session_version` returns the int. Missing or unknown key: full read. Read version key and blob together in one transaction when loading.
- Keep `WATCH` on the blob key (and 15.13's marker) and add the version key. Keep the blob `pipe.get` in `try_save_session`: it merges the stored risk and flags (and does not count in the brief's test, which counts `client.get` only). The brief's "twice" is once by that counter; the RED still holds.
- Write the version key in the same `MULTI` with the same TTL, also in plain `save_session`; delete it in `delete_session` and `delete_user_data` (15.13 asserts that no `solace:therapy:*` key is left).

**Files:** brief's four plus the test, one real-PG case for `next_session_number` under RLS in `tests/realinfra/therapy-service/` (brief says no Docker; the query is new SQL).
**Pinned tests:** `test_redis_session_repository.py`, `test_mvp_192_*` and `test_mvp_195_*` patch store methods: run them all; fakes that subclass or stub the store need `get_session_version` or the service must `getattr` it.
**Real dependencies:** 15.9, 15.13 (marker, delete paths), 15.16 (envelope; `user_id` and `version` stay in clear). 15.19 is lane only.
**Rulings:** 1. Version plus write stamp, not version alone - a missed escalation is worse than one extra read - cost if wrong: a few lines. 2. A failed number read fails the start, as the plan save does - cost if wrong: no new session while Postgres is down (crisis screening of chat is in the orchestrator).
**Traps:** abandoned sessions keep their number only while Redis holds the 14 day counter; say so in the report. Update the module docstring's "NOTE (deferred)" about numbering.
**Proof (Docker for one case):** new files, therapy suite, `tests/realinfra/therapy-service`.

## WS-15.21 (ready-with-addenda)
**Stale in the brief**
- The `system` role is already refused (`MessageRequest._only_the_two_speakers`, WS-15.5; a missing role counts as user, keep that). That named test passes today: RED comes from the other cases. Keep the validator; add `max_length=50` on the list.
- `message` today has no bound at all; add `min_length=1, max_length=10000`.
- `session_manager.py` still has the TODO, `repository` and `_repository`. Keep the `SessionRepository` class (the Redis store subclasses it); remove the parameter, the attribute, the `persistent_storage=` log field. `main.py` passes settings only.
- Homework: de-duplicate by **title** (technique ids are random per process; "Mindfulness of Breath" and "Body Scan" share one template). Compute the title (template name, else `Practice: <name>`) and check `session.homework_assigned` BEFORE `assign_homework`; a repeat returns None, so the response lists nothing and the counter does not move.

**Files:** brief's four plus the test. No `api.py` edit. The safety half of MVP-319 (R10) is not this task.
**Pinned tests:** none found (`test_session_manager.py` never passes `repository`; no test sends an empty message).
**Real dependencies:** 15.9 (same service file); 11.9 for the history shape `{role, content}`. 15.20 is lane only.
**Rulings**
1. A history entry's content over 10 000 characters is cut to 10 000, not refused - a long earlier reply would otherwise fail every later turn of the thread - cost if wrong: one validator.
2. A `message` over 10 000 stays a 422 (no screen in therapy): the orchestrator screens first and caps chat at 4000, and therapy is not in the Caddyfile - cost if wrong: a direct internal caller gets no page for an oversized text.
3. The manual homework route is not de-duplicated - the caller asked for it.

**Hand-offs:** none open. **Traps:** measure `context` as `len(json.dumps(v).encode())`; validator messages must not quote the value. Run the WS-11.9 contract `message.json` through the new bounds.
**Proof:** new file, therapy suite, `tests/contracts`. No Docker.

## Order and work no task owns
- [integrator] **Order: 17, then 19+21 as one run, then 18, then 20**, in a second therapy worktree that starts when 15.10 and the watch-window task are built, beside 15.11 to 15.16. 17, 19 and 21 wait for no W3 task; 18 waits for 15.14, 20 for 15.13 and 15.16. The second lane to land rebases `domain/service.py` and runs the therapy suite again. This takes four steps off the longest chain of the program.
- [integrator] `GET /status` needs `require_service_permission(READ_THERAPY)`: give it to 15.11 (see WS-07.9).
- Unowned: (a) stepped-care referral never reaches a chat user (orchestrator `context={}`, `initial_message` dropped, no PHQ-9 intake); (b) the orchestrator never ends therapy sessions, so no records, counters or durable numbers in the pilot; (c) a new session starts at risk NONE, so exposure is allowed again for a user who was at risk in the last session; (d) the D-06 watch-window task is not in `TRACKER.md`; (e) the LLM and `TreatmentPlanner._get_phase_techniques` can still name exposure.

# Area: memory-personality-analytics


Read against the worktree `wt/w3final` (HEAD 6d1abf2, W3 held commits joined). Nothing was run: every "breaks" below is from reading the code.

## Order and shared files

- Three lanes, no shared source file: memory (17.15 then 17.16), personality (18.15, 18.16, 18.17), analytics (18.18 then 18.19). Serial inside a lane. Each lane can start now. [integrator] 18.15 and 18.18 are running (worktrees `ws1815`, `ws1818`). WS-18.8 (W2, not started) edits personality `domain/service.py` and `api.py`: it is the second to land and rebases. WS-07.11 edits analytics `api.py` and `test_mvp_237_event_time.py` after 18.18, and memory `api.py`.
- All W2/W3 code these tasks need is already in w3final (17.5, 17.6, 17.7, 17.9, 17.11, 17.12, 17.14, 18.6, 18.11, 18.12, 18.13, 18.14, 06.9 bridge). No task here waits for unbuilt work to be built and tested.
- Commands: the PowerShell lines in the briefs are stale.
  `export PYTHONPATH="$PWD:$PWD/src" ENVIRONMENT=test TELEMETRY_ENABLED=false; .venv/bin/python -m pytest <path> -o "addopts=" -p no:logging -q`
  Real infra: add `SOLACE_REQUIRE_REALINFRA=1`. Checkpoint: `.venv/bin/python docs/mvp/exec-state/tools/mvp_exec.py checkpoint "<task>:head"`.
- Never log `str(exc)`; log `error_type`. Cite crisis text by id only.

## WS-17.15 (ready-with-addenda)

**Stale in the brief**
- Line numbers are wrong. Go by name: `generate_summary`, `_identify_techniques` (consolidation.py), `assemble_context`, `_consolidate`, `_SUMMARY_LABELS`, `_summary_to_memory_record` (service.py).
- `store_therapeutic_event` now raises `NotImplementedError`. Delete it with `get_user_events` and `get_crisis_events`; keep the `therapeutic_events` Table and the erasure DELETE. `test_mvp_060_write_path.py:~586` calls `store_therapeutic_event`: delete that case.
- A crisis summary is already screened and marked by `_apply_crisis_retention` (17.7), but only on the cached record. `session_summaries` has no mark column.
- **Nothing writes turns to `/session/message` today** (WS-11.12 does it; [integrator] it is running in `ws1112`). Until it lands, this feature finds no records in the running stack. Build and test do not wait; say it in the report.

**Declare (beyond the brief)**
- `domain/consolidation.py` also: `SummaryResult` and `ConsolidationOutput` carry `crisis: bool`, `crisis_categories`, `crisis_level`.
- `services/memory_service/tests/test_mvp_144_crisis_retention.py`: breaks. `LABELS` and `test_mvp_144_a_crisis_summary_has_no_category_from_a_label` expect technique labels from USER messages. Say the technique words with `role="assistant"`. Add `get_session_records` to `_NoFacts` (else it now fails for the wrong reason).
- `tests/test_mvp_060_write_path.py`: `_RecordingRepo` and `_GatedStores` need `get_session_records`.
- `tests/test_mvp_145_no_phi_egress.py`, `test_mvp_146_durable_context.py`, `test_mvp_061_read_path.py`, `test_mvp_062_erasure_every_store.py`: only if their fake repos fail for the two new methods. Do not weaken an assertion.
- [integrator] (this file is also open in WS-12.3 step 2: write these lines last and rebase them) `docs/CLINICAL-VALIDATION.md`: record the summary sentence and the memory crisis-retention rule (plan request R-17-09; no task owns it).

**Rulings to take**
1. Records to consolidate = `get_session_records` rows (filter `user_id` and `tier == "tier_3_session"`) UNION the process tier, by `record_id`, ordered by `created_at`. Repo-only would lose cached records and break 17.7's tests. Pass `limit=5000` (the default 500 is oldest-first and would cut the end of a long session). A read failure is `_durable_read("consolidation_records")`.
2. The lazy trigger never costs the context: catch every error around it, log `error_type`, remove the `(user, session)` from the seen set so it retries. It runs BEFORE `_context_background`, so the same call gets the new summary.
3. Call the public `consolidate` (user gate, erasure and ownership checks). Lazy flags: facts True, summary True, graph True, decay False. Add the pair to the seen set before the first await; `_forget_user` removes that user's pairs.
4. Fewer than `min_message_count_for_summary` records and no crisis: do not consolidate at all (facts would be stored again at every new session). A crisis session is summarized whatever its size. Put this in the service, not in the SQL: the brief's real-infra test stores one record per session.
5. Screen every message whose role is not `assistant`/`system` (a missing role counts as user), in `asyncio.to_thread` (about 3 ms each; the orchestrator's memory timeout is 3 s). A screen that raises = crisis. Also count stored records with `is_safety_critical` and `crisis_source != "screen_error"` (legacy keyword): sentence says `categories: unspecified` when there is no code.
6. A crisis summary has NO "Key concerns" and no emotion list: no quote of the user (D-04), codes only. Then it may stay in the context (closes hand-off 769).
7. Mark from the pipeline flag, not by re-screening the labelled text: `_apply_crisis_retention` alone would cut labels and could see nothing. Force permanent/1.0/safety-critical and the categories when flagged; keep the screen path for the rest (17.7's tests monkeypatch `generate_summary`).
8. Stored mark without a migration (hand-off 678): `_summary_to_memory_record` treats a `summary_text` that starts with `Safety: crisis indicators detected` as permanent, importance 1.0, safety-critical. Only the pipeline writes the start of a summary. In `retrieve_memories`, always fetch summaries and filter by the record's importance (today `min_importance > 0.8` skips the query; check test_mvp_061 for a pin).
9. Summary without session state: `message_count = len(records)`, duration from first to last record, `session_date` = last record's time (today it would be "now" with count 0). Keep `session_number = 1`; the brief's fake has no `get_max_session_number`.
10. Keep `_SUMMARY_LABELS` able to read the new form (optional `Safety: ...` prefix, then `Session with N exchanges.`) (hand-off 681).

**Traps**
- `key_topics` shows five; put `crisis` first or it is cut.
- `_identify_techniques` keeps its `list[str]` signature (test_consolidation calls it); only the caller filters to assistant messages.
- A session summarized while still open on another device is not summarized again (NOT EXISTS). Accept and report; `/session/end` would replace it.
- Wrap `get_latest_unsummarized_session` in `_durable_read`.

**Real dependencies:** none unbuilt. WS-11.12 only for effect in the stack. 17.16 comes after (same files).

**Hand-offs:** 496 (`_durable_read`, archived rows), 678, 681, 769. Lines 989, 992, 993 and 995 (`triple_stored`; [integrator] 990, 991 and 994 are other hand-offs and stay open) are already done in w3final (`semantic_memory.py:240`, offender list is `[]`): tick, no edit.

**Proof:** the two new files, `services/memory_service/tests`, `tests/integration/test_session_lifecycle.py`, `tests/realinfra/memory-service`, `tests/clinical`, `tests/contracts`.

## WS-17.16 (ready-with-addenda)

**Stale in the brief**
- The second concurrent `end_session` no longer raises `KeyError` (the pop is already `pop(..., None)`); RED is `[1, 1] != [0, 1]`.
- **Do not pop the session before the awaits.** `_consolidate` reads `_active_sessions` for session number, count, duration; and `test_mvp_060_a_failed_consolidation_write_is_raised_and_can_be_repeated` requires the session to stay open after a failed write. Instead: a `_ending: set[UUID]`, checked and added under `_tier_lock` before any await (a second caller gets the empty result), discarded in `finally`.
- In-memory decay is in `_apply_decay_model`; line numbers are wrong everywhere.

**Declare:** as in the brief, plus `test_mvp_060_write_path.py` only if a fake needs `archive_below_threshold` (not with the flag off). Registry entry for `MEMORY_SERVICE_ENABLE_DECAY_ARCHIVAL`: add `deploy/env/env-contract.yaml` and the rendered `.env.example` (plan R-17-02; no task owns it); run `tests/deploy/test_env_contract.py`.

**Rulings to take**
- Decay and archive both exclude `is_safety_critical` rows and never-decay categories, in SQL and in memory. Archive runs only with the flag, under `_durable_write("decay")`; `memories_archived` = its rowcount, else 0.
- Strength = `exp(-rate * days since coalesce(accessed_at, created_at))`, clamped to [0, 1], no stored strength in it.
- Hand-off 676 (permanent records never leave the process cache): with a durable store, evict them too once the tier limit is passed ONLY if no test pins it; without a store keep as is. If in doubt, leave it and record it as parked: evicting the only copy of a crisis record is worse than memory growth.
- Hand-offs 597-602 (stemming, negations, English-only list in `hybrid_search.py`): not in this task's files; comfort only, crisis history has its own section. Park to `docs/POST-MVP-BACKLOG.md` with a Ruling.

**Traps:** keep `func.exp(`, `func.greatest`, the `case` of per-category rates and `decay_factor` as fallback (test_sprint5_regression, test_rev29_a4_reconcile, test_decay_unit_consistency read them). Add to the real-infra test one row with `is_safety_critical` true and a NON-permanent category (set by superuser): the brief's crisis row is already permanent, so it proves nothing about the new exclusion.

**Real dependencies:** WS-17.15 (same files). **Proof:** the two new files, memory suite, `test_session_lifecycle.py`, `tests/realinfra/memory-service`, `tests/deploy/test_env_contract.py`.

## WS-18.15 (ready-with-addenda)

**Checked:** all defects are there. Weight of RoBERTa is already 0, but the stub still runs, adds evidence markers and its confidence.

**Declare (beyond the brief)**
- `tests/test_mvp_304_persist_before_cache.py`: **breaks**. Two fake detectors return `DetectionOutcome(SCORES, ())` and `DetectionOutcome(REFUSED_SCORES, ())` (lines ~254, ~437); with the early return nothing is stored. Give both a source, e.g. `(AssessmentSource.LLM_ZERO_SHOT,)`.
- `tests/test_mvp_171_detect_sources.py`: **breaks**. `test_mvp_171_failures_log_no_exception_text` expects `roberta_detection_failed`. Set `ensemble_weights_roberta=0.5` and monkeypatch `RoBERTaPersonalityDetector.is_trained` to True.

**Must do**
- `is_trained` = model and tokenizer present and `_classification_head._weights_loaded`.
- Filter by `has_evidence` and weight > 0 before `_source_weights`, the sums, the evidence list and `overall_confidence`.
- In `detect_personality`, the no-evidence return calls `_refuse_erased` again first (an erasure during detection still answers 410).
- LIWC below `min_word_count` (20 words) = no evidence.

**Rulings:** none needed beyond the brief. **Hand-offs:** 505 (from WS-18.6): all three parts close here. **Real dependencies:** 18.6, 18.12 (in). **Proof:** new file, `services/personality_service/tests`.

## WS-18.16 (ready-with-addenda)

**Stale in the brief (much is done by 18.12)**
- `ProfileStore(ttl_seconds, clock)` exists, with a timer sweep and `_drop`; the orchestrator passes the TTL only with a repository. `save` no longer sets `updated_at`; `_update_profile_with_assessment` already does. Left: `max_profiles` + setting, LRU, aggregate trait scores.
- Locks are a `WeakValueDictionary`: **do not prune by hand**. The brief's `len(store._locks) == 3` is wrong: assert `== 0` (test_mvp_304:304,310 pin it).
- The brief's TTL test and `updated_at` test are green before the change; the RED comes from `max_profiles`, `max_cached_profiles`, `trait_scores`.

**Must do**
- LRU order in its own `OrderedDict` (`_cache_timestamps` must stay in save order); `get` moves to the end; `save` adds; eviction and delete go through `_drop`, which clears all three.
- `_aggregate_scores(current, new, *, sample_count=...)`: five `TraitScoreDTO` (all traits, even if the input has none), bounds `margin = 0.15 * (1 - confidence)` clamped to [0,1], markers: new's first then current's, max 3; `assessed_at = new.assessed_at`.
- Add `PERSONALITY_SERVICE_MAX_CACHED_PROFILES` to `deploy/env/env-contract.yaml` + rendered `.env.example` (plan R-18-02; no task owns it) and run `tests/deploy/test_env_contract.py`.

**Rulings:** in a memory-only run (no repository; strict refuses it) an eviction loses the profile: accept, dev only. `_erased` stays unbounded (one UUID per erasure; bounding it would let an erased user back).

**Hand-offs:** 839, 842. **Real dependencies:** 18.15 (same file). **Proof:** new file, personality suite (incl. test_mvp_172 sweep tests, test_history_persist_roundtrip), `tests/realinfra/personality-analytics` only if Docker is free (trait scores now persist inside the encrypted `ocean_scores`).

## WS-18.17 (ready-with-addenda)

**Stale in the brief**
- In the lifespan the `EventBus` is created AFTER `build_personality_orchestrator`. Move its creation above; keep the bridge start where it is.
- WS-06.9 bridge (`subscribe_all`) is in place.

**Declare (beyond the brief):** `services/personality_service/src/events.py` (hand-off 838: `EventBus._published_events` keeps every event with user id for the life of the process).

**Must do / rulings**
- Bound the history (`deque(maxlen=1000)`; `get_published_events` still returns a `list`) and add `EventBus.forget_user(user_id)`; `purge_user_state` calls it. Test both.
- Publish inside `_apply_assessment`, under the user lock, after `_cache_profile`, once (not per conflict retry), and not if `user_id in self._erased`. Under the lock the outbox row exists before the erase takes the lock, so `erase_user_events` removes it.
- `ProfileUpdatedEvent.create(profile.profile_id, user_id, assessment_count=profile.assessment_count, version=profile.version)`: ids and counts only. Never publish `TraitChanged` (it carries values).
- Cover `/profile/update` (`update_profile_from_scores`) too: it shares the path.
- A publish failure must not fail a stored assessment (the bus swallows handler errors; keep it so).

**Real dependencies:** 18.16 (same file); 18.15 for the "no-evidence publishes nothing" rule (add that test). **Proof:** new file, personality suite (test_mvp_014, test_mvp_027, test_infrastructure), `tests/integration/test_event_schemas.py`, `tests/contracts`.

## WS-18.18 (ready-with-addenda)

**Stale in the brief**
- The store already clamps future times and counts `records_dropped` / `records_evicted` (18.11). What is left: retention, folding, per-label-set cap, coverage, consumer stop.

**Declare (beyond the brief)**
- `tests/test_mvp_237_event_time.py`: **breaks**. (a) `test_mvp_237_every_category_records_at_event_time` (8 cases) and `test_mvp_241_the_store_reads_naive_times_as_utc` query MINUTE windows 2-3 days back; those are hour buckets now: query HOUR and expect the hour start (or stamp within the last 2 hours). (b) `test_mvp_237_eviction_counts_the_records_and_not_the_buckets` assumes one cap across label sets: record its evicted records under the same label set.
- `test_mvp_109_no_payload_logging.py` (cap-1 drop warning, `consume_loop_error` line): should stay green; keep both event names.

**Must do**
- Fold and expire lazily on `record` AND on `get_aggregated`/`get_statistics` (time passes without writes). Each value in exactly one bucket. Delete empty metrics' buckets. `MetricBucket.values` goes.
- `stop()`: set `_running` False, cancel and await `_consume_task`, then process the remaining batch and queue (safe if never started, and twice).
- `consume_loop` calls `self._metrics.record_failure()` for a malformed event.

**Rulings to take**
- Coverage must not overclaim: `coverage_start = max(store.started_at, now - retention)`; `coverage_complete` = `range.start >= coverage_start` and `records_evicted == 0` (the brief's formula alone says a month report is complete after retention dropped three weeks of it). Fresh store: still equals `started_at`, the brief's test holds.
- Keep 168 h retention (hand-off 502); a replay older than that is dropped and counted.
- Cap the label sets per metric too (1,000; excess is `records_dropped`): the cap per label set alone removes the global memory bound, and label values come from payloads.

**Hand-offs:** 51 (C-7), 502, 504. **Real dependencies:** 18.11, 18.14 (in). **Proof:** new file, `services/analytics-service/tests`, `tests/build/test_mvp_038_lint_gate.py`.

## WS-18.19 (ready-with-addenda)

**Checked:** the three defects are there (`reports.py` compliance and engagement generators; `_handle_therapy_event` takes every `therapy.*`, homework and treatment events too; escalation passes `"NONE"`).

**Declare:** as in the brief.

**Must do / rulings**
- In `_handle_therapy_event`: `therapy.session.started` -> `track_therapy_session_started`; `therapy.intervention.delivered` -> `track_therapy_event`; every other `therapy.*`/`homework.*`/`treatment.*` -> counted nowhere as an intervention (still counted as processed).
- Escalation: `crisis_level = payload.get("crisis_level")`, pass None when absent.
- `messages_received` in compliance = `events.session.message.received`.
- **No service publishes `session.message.received`** (checked by grep): engagement will read 0 messages in the running stack. Do not fake it; say so in the report.
- Hand-off 503 (`event_totals` counts by arrival, not event time): leave; it claims no period. Record a Ruling, or label it "since process start" in the response model's description.

**Real dependencies:** 18.18 (same files). **Proof:** new file, analytics suite (test_reports_render_data, test_consumer_to_report_e2e, test_mvp_108).

## Work no task owns

- Turns are stored only once WS-11.12 lands; `/session/end` has no caller (lazy consolidation is the only path).
- Nothing publishes `session.message.received`.
- Env registry entries R-17-02 (second half) and R-18-02 (W5 part): taken into 17.16 and 18.16 above.
- R-17-09 (clinical record of memory crisis retention): taken into 17.15.
- BM25 stemming/negation hand-offs: backlog.
