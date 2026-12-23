# W3 readiness: the W3 briefs checked against the code of 2026-12-23

One section per task; it corrects the brief. Written before W1 and W2 closed: check paths again before a task starts. Run order: ../plan/W3-order.md.

# Area: deploy-runtime-harness


Checked read-only against `fd6aed9` (2026-12-23), the held patches in `exec-state/pending/` and the running lane of WS-04.8 (worktree `ws048`, uncommitted). No test, container or AWS call was run: compose and Postgres claims marked **[prove]** come from reading, so the builder shows them in RED or GREEN. Each "Ruling" is a proposal until the controller ledgers it.

## Order and shared files

- **Real order: 03.7 (with the generator half of 05.13), then 03.8, then 04.11.** 03.20 needs none of them. 04.10 needs WS-09.9, 09.10 and 09.11 (09.11 is missing in `schedule_dag.json`) and should land after 03.7.
- **Startable now, before W2 closes:** 03.20; the app and unit test of 05.12. 03.7 can be built as soon as WS-04.8 has landed (same lines of compose, contract and `.env.example`).
- **03.7 and 05.13 cannot land apart.** After 03.7 compose reads files; `gen_e2e_env.py` writes only values into `e2e.env`. Every E2E run, dev too, would fail in between. One lane, one landing.
- `docker-compose.yml`, `docker-compose.prod.yml`, `deploy/env/*`, `.env.example`: 04.8 (W2), 03.7, 03.8. `docker-compose.test.yml`: 03.7/05.13, then 05.12. `src/solace_testing/e2e.py`: 05.11 and 08.7 (W2), 05.13, 05.15, 05.16, one after the other. `runtime/bootstrap.py`: 04.8 and 07.5 (W1), then 04.10. `production_guards.py`: 04.8, then 04.11. `src/solace_security/audit.py`: 09.9, then 09.11. `tests/deploy/conftest.py`: 03.20 adds one fixture; rebase only.
- **The full stack is the bottleneck.** 03.7/05.13, 04.10, 04.11, 05.15 and 05.16 each need it, one at a time. Take one strict run for the RED of 05.15 and 05.16 together.
- All briefs give Windows commands, `checkpoint.ps1` and "No git commit". Use CLAUDE.md's commands. DEPLOYREG = `tests/deploy`; BOOTSMOKE = `tests/e2e/test_w0_boot_smoke.py` in dev, then strict; UNIT = plain run; DOCKER = with `SOLACE_REQUIRE_REALINFRA=1`. In this VM source `docs/mvp/exec-state/tools/cloud/images/activate.sh` in the same command as each image build or compose run.

---

## WS-03.7 (ready-with-addenda; after WS-04.8, in one lane with 05.13)

**Stale or wrong in the brief**
- "Consumes: WS-01 NAME_FILE loader" is true for the ten images we build (`docker/entrypoint.sh`). It **exits 1 when NAME and NAME_FILE are both set, also when NAME is empty.** So no overlay may set a secret's plain name any more. `infrastructure/test/compose/llm-dev.yml` sets `LLM_PORTKEY_API_KEY: ""` and `LLM_ANTHROPIC_API_KEY: ""`: remove both lines, or five services do not start in the dev E2E stack.
- **`docker compose exec` does not see what the entrypoint exported.** Healthchecks and `exec` get only the container's configured variables. Fix each one:
  - redis healthcheck: read the password from `/run/secrets/REDIS_PASSWORD`, not `$REDIS_PASSWORD`;
  - `src/solace_testing/e2e.py::provision_clinician` and `docs/runbooks/clinician-onboarding.md:12`: `exec -T user-service /app/docker/entrypoint.sh python -m scripts.provision_clinician ...`. Without it no clinician can be provisioned, and nobody is paged;
  - tests that run `exec redis sh -c '... $REDIS_PASSWORD'`.
- **Generated values must not switch features on in dev.** The brief's `assert all(first.values())` wants every file non-empty. In dev that breaks: `EMAIL_SMTP_USERNAME` non-empty makes the mail client log in to mailhog, which offers no login, so **every mail and crisis page fails**; `LLM_PORTKEY_API_KEY` non-empty turns on the real Portkey route with a false key. Write **empty files** for optional sources: the two `LLM_*`, `EMAIL_SMTP_USERNAME`, `EMAIL_SMTP_PASSWORD`, `SMS_AUTH_TOKEN`, `GOOGLE_OAUTH_CLIENT_SECRET`, `AUTH_PRIVATE_KEY_PEM`, `ALERTMANAGER_SMTP_PASSWORD`, `ENCRYPTION_RETIRED_KEYS_JSON`. Assert "non-empty" and "differs" only for the others. `generate_value("json")` has no generator and would raise.
- Derived rows today have the password as `source` (`REDIS_URL` from `REDIS_PASSWORD`, `DATABASE_URL` from `POSTGRES_MIGRATOR_PASSWORD`, `SAFETY_REPO_POSTGRES_DSN` from `POSTGRES_PASSWORD`, `SAFETY_REPO_REDIS_URL` from `REDIS_PASSWORD`). Give each its own source name plus a `derive` template, or `DATABASE_URL_FILE` would hold a bare password. `EnvVar` refuses unknown keys: add the field there. `file_secret_sources` returns non-derived sources only (03.8's `SecretMissingError` and SOPS file must not ask the operator for a URL).
- Grafana's file variable is `GF_SECURITY_ADMIN_PASSWORD__FILE` (two underscores), so the brief's `f"{v.name}_FILE"` assertion fails for that row. Add a small `file_variable(row)` helper in the registry and use it in compose tests. The strict Grafana entrypoint must read the file too.
- `COMMITTED` lacks WS-04.8's two new dev defaults: `dev-only-insecure-key-32-bytes!!` and `dev-only-insecure-search-hash-salt`. 03.7 removes them from compose; leave both in `FORBIDDEN_VALUES`.
- `01-roles.sh` runs as the `postgres` user and refuses NAME together with NAME_FILE. The wrapper must export the two passwords as root and **unset** their `_FILE` names. Extend `scripts/db/pg_tls_entrypoint.sh` for this and use it in the base file too (`SOLACE_PG_TLS` optional in dev). `POSTGRES_PASSWORD_FILE` is read by the image itself, still as root.
- `test_p1_8_audit_hmac_key_guarded_in_prod` and `test_p2_16_weaviate_api_key_guarded_in_prod` are given to 03.8, but **03.7** removes the text they pin. Do them here.
- [integrator] Add `AUDIT_HMAC_RETIRED_KEYS_JSON` to the contract, both compose files and `.env.example`, as an optional file secret (empty file = no retired key). WS-09.11 reads it; no other task adds it, and without it the audit key cannot be rotated.
- The Alertmanager password is given to 04.11. Between the two tasks a strict relay login would have no password (`render-config.sh` exits 64), so no alert mail goes out. **Take that part here** (see 04.11 for what it needs).

**Files (beyond the brief)**
`scripts/db/pg_tls_entrypoint.sh`, `docker-compose.observability.yml`, `infrastructure/alertmanager/render-config.sh`, `infrastructure/test/compose/llm-dev.yml`, `scripts/test/gen_e2e_env.py`, `src/solace_testing/e2e.py`, `deploy/env/render_env_example.py`, `docs/runbooks/secrets.md` (new), `docs/runbooks/clinician-onboarding.md`, `README.md` (~165).
Pinned tests that the change breaks, all to declare:
- `tests/deploy/`: `test_env_contract.py` (4 cases: registered, unregistered, required sources fail fast, dev defaults), `test_mvp_003_data_plane.py`, `test_mvp_040_strict_exposure.py`, `test_mvp_042_notification_env.py`, `test_mvp_116_dev_db_password.py`, `test_mvp_117_basic_auth_hash.py`, `test_mvp_118_redis_auth.py`, `test_mvp_250_caddy_edge.py`, `conftest.py` (`strict_env_file` writes values, and its secrets directory is empty).
- `tests/security/test_config_secrets_hardening.py`, `tests/scripts/test_mvp_039_gen_e2e_env.py`, `tests/bootstrap/test_mvp_036_alert_rules.py`, `tests/solace_testing/test_mvp_039_overlay_w1_env.py`, `tests/migrations/test_mvp_010_tls_real_pg.py` (only if the wrapper's text or arguments are pinned).
Rewrite each to the same promise in the new form (one source reaches server and clients; no default). Do not delete one.

**Dependencies:** WS-03.6, 03.19 (done); **WS-04.8 (W2) landed**, because it edits the same lines. Nothing else in W2.

**Rulings to take**
1. "Dev must boot with the compose defaults" (CLAUDE.md) now means: after one run of `python -m deploy.env.generate_dev_env`. Why: MVP-349 forbids a working committed secret, and the plan recommends the generator. Cost if wrong: one documented command. The controller updates the CLAUDE.md line.
2. A required strict secret no longer fails the render. It fails at three places instead: 03.8's render, compose at `up` when a mounted file is missing **[prove]**, and `ProductionGuards` for an empty one. Keep `${SOLACE_SECRETS_DIR:?}` in the prod file. In `test_required_strict_sources_fail_fast`, keep the fail-fast check for non-secret sources and for `SOLACE_SECRETS_DIR`.
3. File group: when the generator runs as root, `chown` the group of each file to `SOLACE_SECRETS_GID` (default 1000). Mode 0640 alone gives `root:root`, which uid 1000 cannot read; this VM runs as root.

**Traps**
- `!reset null` and `!override` work only in the **second** compose file (`e2e.py` keeps the prod file second). Use them in `docker-compose.prod.yml` only. Rename the per-service resets there to `LLM_PORTKEY_API_KEY_FILE` and `LLM_ANTHROPIC_API_KEY_FILE`; `test_d04_llm_provider_env.py` checks the `_FILE` forms.
- `docker-compose.test.yml` adds `secrets: [e2e-ca.crt]` to every app service; lists append, so this keeps working.
- A YAML merge replaces a list. Each service writes out its full `secrets` list.
- memory-service has a plain `REDIS_PASSWORD` row beside `MEMORY_REDIS_PASSWORD`; both map to one file.
- `--rotate` on a Postgres volume that already exists locks every service out: the roles keep the old password. Print the `docker compose down -v` note, and say so in the runbook.
- `.env.example` keeps listing secret names today. Render them as a comment that names the file, not as `NAME=`: a developer who fills the line would believe it is used.
- Never open the developer's `.env`; test `scan_env_file` on `tmp_path` only.

**Hand-offs addressed to it:** none by id. Leaves for the owner: run `scan_env_file .env`, revoke the listed keys, then `--blank` (D-07).
**Proof:** `tests/deploy` (unit, then Docker), `tests/security`, `tests/scripts`, `tests/solace_testing`, `tests/bootstrap/test_mvp_036_alert_rules.py` (Docker), `tests/migrations` (Docker), then boot smoke in dev and strict **and one crisis page to a provisioned clinician** (`tests/e2e/test_w1_crisis_alerting.py`), because login, mail and provisioning all change.

---

## WS-03.8 (ready-with-addenda; after 03.7)

**Split**
- **Now, without AWS:** everything in Files: the render tool, the pinned tools image, the round trip in the local container, both runbooks, DEPLOY.md text and tests.
- **Waits:** the real `deploy/secrets/<env>.sops.yaml` and `.sops.yaml` (X-07: the owner's public recipients) and the render on a real host (X-01). Neither blocks the task: tests use throwaway keys under `tmp_path`.

**Stale or wrong in the brief**
- Depends on 03.20 only for names (`ArtifactBucketName`, the tmpfs). It can run beside it; both edit DEPLOY.md (03.20 section 0, 03.8 sections 5 and 6), so land one at a time.
- "copied from the projects' published checksum files": **sops has one, age has none** (only `<asset>.proof`, a sigsum proof). GitHub release files are readable from this session. Values that I read today:
  - sops 3.13.3, `sops-v3.13.3.linux.amd64`: `e5bec3346a873ae91d871550f3e698c1aad962aff462a080e40f25fde17fef6b` (from its `checksums.txt`);
  - age 1.4.0, `age-v1.4.0-linux-amd64.tar.gz`: `63d2f666efd5456eff86c956449ecb322f2b6eb6c5a5af4714ebb318650867cd` (**computed** from the download). Read both again before you commit them.
- `/usr/local/bin/age` in this VM is not ours. Do not use it as proof of the pin.
- The slim Python base has no `curl`, and the Debian mirror is refused here. `install_tools.sh` downloads with `python3` (urllib), then `sha256sum -c`. The age asset is a tarball: check it before unpacking.
- **SOPS writes an empty string as `""`, unencrypted** (`aes/cipher.go`). `scripts/ci/secret_scan.py` reports such a leaf as `sops-plaintext-value`. So optional secrets must be **absent** from the SOPS file, not empty. This changes "every registry source present".
- **The three TLS files are missing from the brief.** The prod file mounts `postgres-ca.crt`, `server.crt` and `server.key` from the same `SOLACE_SECRETS_DIR`, but `render` writes registry sources only and replaces the directory. Without a step for them the strict stack cannot start, and a re-render would delete them.
- `.env.prod` is still pinned in `tests/bootstrap/test_mvp_036_alert_rules.py` (two tests), `docs/runbooks/alerting.md:18` and the headers of the prod and observability files. The new STAGING-BRINGUP text must keep `CORS_ALLOWED_ORIGINS` (`test_mvp_225`), and two cases of `test_mvp_117` pin its `BASIC_AUTH_HASH='` line.
- `EMAIL_SMTP_USERNAME` is already a secret row; only `file_secret_sources` must include it.
- The two pins in `test_config_secrets_hardening.py` move to 03.7.

**Files (beyond the brief)**
`deploy/sops/requirements.txt` (pyyaml, cryptography, cffi, pycparser with their hashes, and a test that every block equals the one in `requirements.lock`), `tests/bootstrap/test_mvp_036_alert_rules.py`, `tests/deploy/test_mvp_117_basic_auth_hash.py`, `docs/runbooks/alerting.md`, `docker-compose.prod.yml` and `docker-compose.observability.yml` (headers only). Not `test_config_secrets_hardening.py`.

**Rulings to take**
1. A source with any `required_in_strict` row must be in the SOPS file and not blank, else `SecretMissingError`. An absent optional source becomes an **empty file** and is named in the report; compose needs the file to exist. `check_encrypted` reports an empty value: "remove it". Cost if wrong: one condition.
2. TLS files: the runbook runs `python -m scripts.db.gen_certs --out /run/secrets/<env> --san postgres` in the same container after the first render, and `render` **carries the three names over** on a re-render (it never touches their content). Set `server.key` to 0400 root. Give the tools image what `gen_certs` needs; it already has `cryptography`. Cost if wrong: one extra command per boot.
3. The settings file is `/etc/solace/<env>.env`, mode 0600. Replace `.env.prod` with it in the documents and pins above.
4. Pin the age hash as computed, with the note "no published checksum file; computed on <date>", after `sigsum-verify` against the `.proof` if it can be installed. If not, say so in the ledger. The brief says to stop; the plan's aim (a pinned, checked tool) is met. Cost if wrong: re-pin one line.
5. Hand-off 233: `scan_env_file` also exits 1, naming `BEDROCK_MODEL_ID`, when the settings file still holds the placeholder `REPLACE_AT_DEPLOY_...`. Whether an id exists can only be checked in AWS: DEPLOY.md, with 03.20.

**Traps**
- `docker run --network none` is right for the render, but the image **build** needs the network.
- `sops --version` may print more than one line or try an update check; parse the first line, and pass an environment of only `PATH` and `SOPS_AGE_KEY_FILE`.
- `test_no_age_private_key_or_secret_store_call_in_the_tree` reads `docs/runbooks`, `infrastructure` and `deploy`: do not write the forbidden words there, not even to say "never use".
- `secret_file_owner` must resolve `REDIS_PASSWORD` (redis as root, memory as 1000), `POSTGRES_PASSWORD` and `WEAVIATE_API_KEY` through `ROOT_READERS_WITH_DAC_OVERRIDE`. WS-03.13 (W4) must not drop `DAC_OVERRIDE` from those containers: hand it on.
- CLAUDE.md still names the AWS Secrets Manager pattern. D-07 (SOPS) wins; do not add a Secrets Manager call.

**Hand-offs addressed to it:** `handoffs.md:225` (STAGING-BRINGUP lacks the strict names; the D-29 locale entry in KNOWN-LIMITATIONS): do both here. `:233`: ruling 5. `:296` (nothing outside the stack watches the monitoring) and `:344` (old PENDING outbox rows can page for old crises at the first boot): write both into DEPLOY.md as pre-start checks for the owner. From `progress.md:82`: the check of `ENVIRONMENT` before compose already exists (`strict-environment-*` configs).
**Proof:** `tests/deploy` (unit and Docker), `tests/security`, `tests/bootstrap/test_mvp_036_alert_rules.py`, `scripts/ci/secret_scan.py` on the tree, `tests/build`. Boot smoke in strict on files that `render` wrote is worth one run: start from a throwaway SOPS file.

---

## WS-03.20 (ready-with-addenda; can start now)

**Split**
- **Now, without AWS:** the policy JSON, the template, DEPLOY.md section 0, the fixture and tests, cfn-lint.
- **Waits for the owner (X-01, X-03, X-08):** attaching the policy, `simulate-principal-policy`, creating the stack, the model ids and the SES steps. "AWS access comes later" changes nothing in this task: it calls no AWS API.

**Stale in the brief**
- "Depends on WS-03.7": no real dependency. It shares only `tests/deploy/conftest.py` (one new fixture).
- The AWS BAA is in place (X-02, 2026-11-02). DEPLOY.md should record it as done, not as an open owner action. The test wants the words "AWS Artifact": keep them in the record.
- cfn-lint: `.venv/bin/python -m cfnlint infrastructure/aws-staging/solace-staging.yaml`.
- The uv hash for 0.8.2, `uv-x86_64-unknown-linux-gnu.tar.gz`, from the release's `.sha256` file read today: `6dcb28a541868a455aefb2e8d4a1283dd6bf888605a2db710f0530cec888b0ad`.
- The template also downloads the Compose plugin **without** a checksum. Same class of risk, same file: add a `DockerComposeSha256` parameter from that release's `checksums.txt`. And v2.29.7 is far older than the 5.8.1 all our compose files are tested with (`!reset`, `!override`, configs with `content`). Raise the default to the tested version, or the first deploy may fail on syntax.

**Files:** as in the brief. No other pinned test reads the template or the policy today.

**Must know**
- `ec2:RunInstances` with `aws:RequestTag/Project` must apply to `instance/*` and `volume/*` only. The image, subnet, security group and network interface carry no request tag: a second statement without that condition, or every create fails. `ec2:CreateTags` needs the `ec2:CreateAction` condition.
- CloudFormation creates the bucket with the deployer's rights: besides Create/Put/Get it needs `s3:PutEncryptionConfiguration`, `PutBucketVersioning`, `PutBucketPublicAccessBlock`, `PutLifecycleConfiguration`, `PutBucketPolicy`, `PutBucketTagging`, the matching Get actions and `DeleteBucket`.
- One action in two statements: the brief's `_policy_actions()` keeps only the last one. Keep `iam:PassRole` and `ssm:GetParameters` in exactly one statement each.
- The size limit is 6144 characters without whitespace; the test counts it.
- `/run` is itself a tmpfs that is empty at boot. systemd creates the mount point for an fstab entry; in UserData still run `mkdir -p` before `mount`.
- UserData is inside `Fn::Sub`: write shell variables as `${!NAME}`.
- No em dashes in resource names or descriptions.

**Rulings to take:** hop limit 2 lets every container reach the instance role. Accept it as D-04 needs it for Bedrock; 03.8 records it in KNOWN-LIMITATIONS. The role then holds only Bedrock invoke, SSM core and the artifact paths. Cost if wrong: one proxy container later.
**Hand-offs addressed to it:** `handoffs.md:234` (`DENIED_NAMES` covers names, not credentials files or volume mounts). Take it here: a test in `tests/deploy/test_d25_aws_access.py` that no service in either profile mounts a path containing `.aws` or sets `AWS_SHARED_CREDENTIALS_FILE`, `AWS_CONFIG_FILE` or `AWS_WEB_IDENTITY_TOKEN_FILE`. No compose change is expected.
**Proof:** `tests/deploy`, cfn-lint.

---

## WS-04.10 (ready-with-addenda; blocked on code until WS-09.11 lands)

**Stale in the brief**
- "step 6" is not free. After WS-04.8 the order is: guards, logging, Postgres, Redis, **PHI codec**, service tokens, event plane, refresher. Put audit **directly after the codec and before the service tokens**, so no consumer runs without a trail. Update the numbered docstring.
- Depends on more than 04.8: **WS-09.9, 09.10 and 09.11 (W3)**. `solace_security.audit_runtime` does not exist today, and the import is at module level: `bootstrap.py` cannot load without it. Add 09.11 to the DAG.
- `validate_hmac_key_for_environment` in `src/solace_security/audit.py` compares with `"production"` only. [integrator] WS-09.9 fixes that, with its RED for staging; this task only checks that it is there and does not edit `audit.py`. An own-strict service with a lax bare variable is already refused by `assert_environment_consistency`.
- `test_mvp_332_runtime_lifecycle.py:19` and `:91` pin the required names for specs with `audited=False`; they stay green.

**Files:** `src/solace_infrastructure/runtime/bootstrap.py`, new `tests/bootstrap/test_mvp_091_audit_wiring.py`, `tests/bootstrap/conftest.py` (`fakes`: set `AUDIT_HMAC_KEY`, stub or reset the audit runtime), `tests/bootstrap/test_service_conformance.py` (`_probe_env` gets `AUDIT_HMAC_KEY`).

**Must know**
- Eight services have `audited=True`; analytics has not. `notification-service` is audited without handling PHI.
- **Dev:** `configure_service_audit` refuses a key shorter than 32 bytes in every environment. On today's compose default (`AUDIT_HMAC_KEY` empty) all eight services would answer `/ready` 503. Land **after 03.7**, whose generator writes the key. If it must land earlier, add a public dev default to compose and to `FORBIDDEN_VALUES`, as 04.8 did.
- Use `component_start_failed(runtime, "audit", exc)`: fatal in strict, degraded elsewhere. It gives `StartupDependencyError.component == "audit"`, as the test wants. For `AuditConfigError`, first log its fixed text (it names a variable, no value); for any other error the class name only.
- `runtime.pg_pool` is None in dev when Postgres did not start. Do not call `configure_service_audit(None)`: treat it as a failed component.
- An audited spec without `uses_postgres` is a programming error: raise it in `ServiceRuntimeSpec` or fail the component. Do not skip in silence.
- The brief's stub `pytest.fail` in `test_unaudited_service_skips_audit` works because it must not be called.
- `configure_service_audit` runs no query, so a missing table would show only at the first write. In strict the schema-head check covers it (slot 011 is in the chain), but **slot 011 is amended by 09.10 under the same revision id**: a database that is already at head passes without the table. Recreate every dev and E2E volume after 09.10.
- Register no shutdown closer unless 09.11 gives one. Check for `reset_audit_runtime` in tests.

**Rulings to take:** readiness `audit` is critical in every environment (the brief). A failing audit **write** never blocks a request or a crisis page: `audit()` does not raise (09.11). Cost if wrong: one flag.
**Hand-offs addressed to it:** `handoffs.md:48` (with 09.11) and `:66`: closed by this task. `:367` (`solace.audit` is a compacted topic, so no trail): nothing publishes to it and the trail is Postgres; tick it with that note. The docs line asks for MVP-364 in this task's Covers.
**Proof:** `tests/bootstrap` (with the conformance probes), `tests/solace_security`, `tests/integration` (`test_audit_chain.py`), all nine service suites, boot smoke in dev and strict: every audited service shows `audit` ok on `/ready`.

---

## WS-04.11 (ready-with-addenda; after 03.7 and 03.8; last of the secrets chain)

**Stale in the brief**
- The Alertmanager half moves to 03.7 (see there). What it needs: read the file **before** the control-character loop in `render-config.sh`; refuse a missing or unreadable file and NAME together with NAME_FILE with exit 64 and the variable name only; drop exactly one trailing newline; accept an empty file when there is no username. In dev the file is group-readable; in strict it belongs to 65534.
- `KNOWN_DEV` lacks the current defaults: `solace_app_dev_only`, `solace_migrator_dev_only`, `solace_superuser_dev_only`, `solace_redis_dev_only`, `dev-only-insecure-key-32-bytes!!`, `dev-only-insecure-search-hash-salt` (04.8) and the dev bcrypt hash. Add their digests.
- **The two Fernet values are in `KNOWN_DEV`, but no service has `FERNET_*` in its required set**, so checking only `required` never sees them. See ruling 1.
- `strict_secrets` returns no `REDIS_URL` and no `AUDIT_HMAC_KEY`. That is enough for the default set only.

**Files:** `src/solace_security/production_guards.py`, new `tests/bootstrap/test_mvp_349_secret_source_guards.py`, **`tests/bootstrap/test_mvp_031_production_guards.py`** (its `strict_ok` fixture sets no `_FILE` names, so at least the four "passes" cases would turn red), `tests/bootstrap/conftest.py`. Drop the observability file and script when 03.7 has them.
Tests that let the real guard run in strict: `services/memory_service/tests/test_env_consistency_startup.py`, `tests/solace_security/test_env_consistency.py` (consistency only, expected green). Every other strict service test stubs `assert_startup`. Run all nine service suites; a red names a missing `_FILE`.

**Dependencies:** 03.7 and 03.8. **Not before the strict E2E generator writes files (05.13), or no strict stack starts.** 04.10 for `AUDIT_HMAC_KEY` in the required set (order only).

**Rulings to take**
1. Two scopes. Provenance, entropy and "known value" for the required names. In addition, the known-value digest check runs over **every variable that has a `<NAME>_FILE` sibling**, so `FERNET_*`, `WEAVIATE_API_KEY` and `EMAIL_SMTP_PASSWORD` are covered. Cost if wrong: one loop.
2. `REDIS_URL`: measure the password part, not the URL; the fixed text would always pass. A 16-character password then has too few bits and is refused, although `_check_redis_url` allows it. Our generators write 32 characters. Say so in the message.
3. No opt-out variable for the provenance rule. Strict without files does not start.

**Must know**
- Strip surrounding whitespace before the digest, as `_check_forbidden_values` does; otherwise a trailing newline hides a known value. Compare lower-case too.
- Random values pass: 64 hex characters give about 3.8 bits per character, `token_urlsafe(24)` about 4.5 (about 144 bits). Do not set the floor higher. Check it in a test with 200 generated values of each registry format, so it cannot be flaky at a deploy.
- Keep the existing `FORBIDDEN_VALUES` messages; suites pin them. A value may give two violations.
- `POSTGRES_USER` and `POSTGRES_SSL_MODE` are not secrets and stay outside.
- Names only: no value, length or digest in a violation or a log line.
- Provenance can be faked by setting `NAME_FILE` by hand; the entrypoint refuses both together. That is good enough: this guards against mistakes, not against an attacker with the environment.

**Hand-offs addressed to it:** none.
**Proof:** `tests/bootstrap`, `tests/solace_security`, `tests/deploy`, the nine service suites, `test_mvp_036_alert_rules.py` (Docker), boot smoke in strict (from files) and dev.

---

## WS-05.12 (ready-with-addenda; app and unit test can start now)

**Stale or wrong in the brief**
- `key = jwt.PyJWKClient` in the example is a leftover line. `_load()` and `_verify()` do not exist: write them. Load the file by path (the directory has a hyphen), as `tests/solace_testing/test_mvp_039_fake_llm.py` does.
- user-service sends **PKCE** (`code_challenge`, S256). The stub must keep it and check `code_verifier` at `/token`, and compare `redirect_uri`; otherwise a broken PKCE passes every test. Add both to the RED, with a request without PKCE still allowed.
- "`GOOGLE_OAUTH_CLIENT_SECRET` comes from the per-run env file": after 03.7 it is a **file**, and the plain name beside it stops the container. The stub's own copy: mount the same secret in `stub-oidc` and run it through `/app/docker/entrypoint.sh`. The generator must write a value in both profiles (it has a rule already).
- Today's user-service ignores the four `GOOGLE_OAUTH_*_URL` variables (`oauth_google.py` uses constants; WS-08.9 changes that). So this task proves only the stub, not a sign-in.

**Files (beyond the brief)**
- `src/solace_testing/e2e.py`: `OVERLAY_SERVICES` and `OVERLAY_USER_ENV_KEYS`.
- `tests/solace_testing/test_mvp_039_e2e_helpers.py`: pins `OVERLAY_SERVICES == {"fake-llm", "mailpit"}` and the exact user-service keys.
- `infrastructure/test/README.md`.
- `tests/e2e/test_mvp_039_stack_selftest.py` only if the stub gets a new top-level secret; it pins that set exactly. Reuse `GOOGLE_OAUTH_CLIENT_SECRET`, then there is none.

**Dependencies:** WS-05.4 (done). App and unit test: none. Overlay half: after 03.7/05.13 (file secrets) and 05.11 (W2, same `e2e.py`). Real consumer: WS-08.9, then 05.16.

**Must know**
- The digest-pinned Python and uv lines must be the same text as in the service Dockerfiles: the cloud image tool rewrites exactly those references. Run as uid 1000.
- `python-multipart` is in the lock (form body of `/token`). Do not add a package.
- `POST /__control/identity` has no authentication. Publish no port, and state "TEST ONLY" as fake-llm does. Keep the identity per call or lock it: tests run one after another on one stack.
- Codes: random, single use, 60 s. `client_secret` with `hmac.compare_digest`. Log no code, token or secret; start uvicorn with `--no-access-log`, because the authorize URL carries the state.
- Setting the client id turns Google sign-in **on** in both E2E profiles. After WS-08.10 strict start-up then requires the redirect settings; the overlay sets both.
- `email_verified` false must be possible: 05.16 and WS-08.12 need it.

**Rulings to take:** none beyond the above. **Hand-offs addressed to it:** none.
**Proof:** `tests/solace_testing`; one image build; `tests/deploy`; a dev boot smoke together with the next stack run.
Sonnet is right.

---

## WS-05.13 (ready-with-addenda; same lane and landing as 03.7)

**Stale or wrong in the brief**
- **"Dev is unchanged" is wrong.** After 03.7 the dev compose file reads the same files. The generator writes secret files in **both** profiles.
- **"mode 600" is wrong for this host.** App containers read as uid 1000. A 0600 file owned by root stops all nine services. Use 0644 inside the 0700 run directory, as the WS-03 plan asks (`--mode 0644`) and as the CA files already have. `mailpit.key` and `server.key` keep 0600.
- The real dependencies are 03.7, 05.4 and 05.21. **Not** 05.12, and 05.11 only because it edits the same `e2e.py`.
- "XFAIL at their hops": if 03.7 lands with it, the tests pass at once and a manifest entry would **fail** as an early pass. Take the RED before 03.7's compose change (first hop `no_secret_env`), record it in the report, and add **no** manifest entries. Drop `expected_failures.yaml` from the files unless a hop is really still red.
- `REDIS_URL` in the generator is derived already; add `DATABASE_URL` and the two `SAFETY_REPO_*` sources. Better: call `deploy.env.registry`'s derive code, so there is one rule.

**Files (beyond the brief)**
- `tests/deploy/test_mvp_042_notification_env.py::test_the_e2e_generator_covers_the_real_registry` (reads names from `e2e.env`; look in both places now).
- `tests/scripts/test_mvp_039_gen_e2e_env.py`: `_env()` reads `e2e.env`; the file list and mode cases change.
- `tests/solace_testing/test_mvp_039_e2e_helpers.py`: `secret_value`, scrubbing.
- `scripts/test/e2e_stack.ps1` if it reads a value by name.

**Must know**
- **Error scrubbing breaks silently.** `_hidden_values(env_file)` reads `e2e.env` only. When the secrets move out, compose errors and `provision_clinician` errors could print one. Read the values in `<run>/secrets` too, and add a test.
- Keep `E2E_BASIC_AUTH_PASSWORD` in `e2e.env` (`env_value`), or move it with a matching helper.
- Empty optional files as in 03.7. In dev `EMAIL_SMTP_USERNAME` must be empty, because the dev mailpit offers no login. `ENCRYPTION_RETIRED_KEYS_JSON` keeps `{}`.
- `caddy_env` hop: the allowed set has `BASIC_AUTH_HASH_FILE` now, not `BASIC_AUTH_HASH`.
- `no_secret_env`: compare whole values **and** substrings, or a password inside a URL is missed. Skip empty values and values under 8 characters. Add postgres, redis, grafana, caddy and alertmanager to the containers that are checked.
- `log_secret_scan`: print only the secret's name and the service. `Stack.logs()` holds everything; never put it into an assert.
- `missing_secret_fatal`: a file that is moved away makes `docker start` itself fail, and the restart policy may loop. Do it in two steps: (a) an **empty** `AUTH_SECRET_KEY` file: the container exits non-zero and never answers `/live` (this proves our guard); (b) the file missing: the restart fails. Judge with `docker inspect` `State.ExitCode` and `RestartCount`, not only "exited". Restore in `finally` and wait until user-service is live, or every later test fails.
- The run directory is deleted at the end; its secrets are synthetic. No SOPS file and no age key here.

**Rulings to take:** as above: land with 03.7; no manifest entries when green. Cost if wrong: one manifest edit.
**Hand-offs addressed to it:** none.
**Proof:** `tests/scripts`, `tests/solace_testing`, `tests/deploy`; then the new file and the whole of `tests/e2e` in strict, and boot smoke in dev.

---

## WS-05.14 (ready-with-addenda; after WS-05.10 and WS-06.11)

**Stale or wrong in the brief**
- `UserErasureCompletedKafkaEvent` does not exist yet. **WS-06.11 (W3) really has to land first**: a contract whose type is not in `EVENT_REGISTRY` is refused. The DAG lists no such edge; add it. `test_contract_coverage.py` and the manifest come from **WS-05.10 (W2)**.
- Three existing tests in the same file loop over **every** event contract and would turn red:
  - `test_crisis_chain_covers_every_producer` asserts `consumer == "notification-service"`. Filter it by the three crisis event types.
  - `test_crisis_detected_contracts_carry_the_if06_rules` reads `metadata.source_service`, `metadata.correlation_id` and `user_id` rules on every contract. So the completion contracts need those three rules too; the brief lists none of them.
- "`stores` is an object of integers" cannot be written as a rule: the kinds are `categories`, `uuid`, `escalation_reason`, `equals`. The event class already demands `dict[str, int]`, and `validate_event_contract` checks the example against it. Leave the rule out; do not extend the framework. Add one test that a string count is refused.
- Directory names are the short ones: `user__orchestrator`, `orchestrator__user`, and so on.

**Files:** the 14 contract files, `tests/contracts/test_event_contract_files.py`, `tests/contracts/test_contract_coverage.py`, `tests/contracts/expected_failures.yaml`, `tests/contracts/README.md` (one paragraph on the chain).

**Must know**
- In the completion example `metadata.correlation_id == erasure_request_id` and `causation_id` is the id of the `user.deleted` event (WS-14.13). For `user.deleted` the correlation id is the request id (WS-14.16). A rule cannot compare two fields: assert the equality in `test_erasure_chain_...`.
- `user.deleted` has `reason: str | None`. The only values are `user_request` and `admin_request`; use `user_request`.
- Store names in the examples must be the real ones: `orchestrator_checkpoints`, `orchestrator_threads`, `event_tables`; `escalations`, `safety_assessments`, `safety_plans`, `safety_in_memory_state`; `notification_delivery_records`, `notification_risk_windows`, `crisis_episodes_pseudonymized`; `memory_postgres`, `memory_redis`; `diagnosis_postgres`, `diagnosis_redis_session`; `personality_postgres`; therapy: take them from its `gdpr` code. Every service adds `event_tables`.
- user-service is not one of the seven: it erases locally. Weaviate is off by default, so no `memory_weaviate`.
- `solace.users` keeps events 7 days, and `user.erasure.completed` keeps the raw user id: ids only, never a name or an email.

**Gap in the briefs:** this brief says that each PHI service verifies its completion event, and none of the seven briefs (11.18, 12.12, 13.14, 15.13, 16.13, 17.11, 18.12) does.
**[integrator] Ruling:** as the plan says, each of the seven adds one small producer test to its own suite and removes its own manifest entry; all seven sections now say so. The coverage guard of 05.10 looks in the producer's suite, so it needs no change. A central test in 14.13 would not show that a service passes its real name. Cost if wrong: seven small tests that could have been one.
**Order:** when a service task lands before 05.14, 05.14 adds no manifest entry for it. 14.16 needs these files only for `test_mvp_357_user_event_contracts.py`; do not hold 14.13 or 14.16 for 05.14.
**Hand-offs addressed to it:** none.
**Proof:** `tests/contracts`, `tests/solace_testing` (`test_mvp_039_manifest_plugin.py` loads every manifest), `run_suites.py --tier contract`. No Docker. Sonnet is enough; the review stays security-critical.

---

## WS-05.15 (ready-with-addenda; after 05.13; the turn to green is the end of phase B)

**How to use the machine.** On the stack of phase A the suite cannot reach the hops in the brief: `POST /auth/reauth` (WS-08.8) does not exist, so the erasure tests stop at the first helper call. Pins made then need a full second pass, as with WS-05.11. **Ruling:** build the helpers, the test bodies and a unit test on a stub stack early (`tests/solace_testing/test_mvp_039_w3_privacy_suite.py`, new, as WS-05.8 did). Take **one** strict RED run with 05.16, with a `cause` per entry. Whoever closes phase B removes the entries on the final strict run. Cost if wrong: one extra strict run.

**Stale or wrong in the brief**
- **Tampering does nothing as written.** Slot 011 (WS-09.10) has rules `ON UPDATE / ON DELETE DO INSTEAD NOTHING`, which also hold for the superuser: the UPDATE changes no row and "tamper" would look undetected. Drop the rule, update, create the rule again (as WS-09.16's own test does), in `finally`, then restore the value and verify again.
- `Stack.sql` wraps one statement in `WITH t AS (...)`: neither `DROP RULE` nor `SET ROLE` can go through it, and it runs as superuser, which skips RLS. Add `sql_as_app(stack, user_id, query)`: one psql script with `BEGIN; SET LOCAL ROLE solace_app; SET LOCAL app.current_user_id = :'p1'; <query>; COMMIT;`. Add `sql_script` for the tamper step. Prove first that A's rows are **visible** as user A, or "0 rows" is empty proof.
- **`chain_seq` is not always contiguous:** WS-09.11 takes `nextval` before the INSERT, and a failed write leaves a gap. Assert strictly rising numbers, one row without a predecessor, and `previous_hash` equal to the `event_hash` of the row before.
- Event types are stored in lower case: `auth_login_succeeded`, `phi_read`, `account_deleted`.
- `phi_capture_scan`: "no email or display name in **any** mailpit message" cannot hold. The user's own verification mail carries both, and a page shows a patient line when the user gave `crisis_contact`. Scan messages **not** addressed to the user, and do not give that consent. The crisis marker must be in no message at all.
- The 120 s: seven consumers, one group each; one retry already takes seconds. Judge by the status route, then check the stores once.

**Files (beyond the brief):** the new stub-stack test above, `tests/solace_testing/test_mvp_039_e2e_helpers.py`.

**Dependencies.** To write: 05.13, and 05.11 (W2: chat helpers, `WsClient`). To turn green: WS-06.11, 07.8, 08.8, 08.14, 09.12, 09.16 (the verify CLI), 11.18, 12.12, 13.14, 14.13 to 14.16, 15.13, 15.14, 16.13, 16.14, 17.11, 17.12, 18.12; and from W2 07.5 (W1), 10.10, 11.7, 14.10, 15.8, 16.8, 17.5.

**Must know**
- `PHI_TABLES`: do not hand-write it. Ask `information_schema` for every table with a `user_id` or `subject_user_id` column and subtract a short, commented list of kept tables: `users`, `consent_records`, `audit_events`, `erasure_requests`, `crisis_alerts`, `escalations`, `event_outbox`, `event_dead_letter` (each with its own check). A new table then fails the test instead of hiding. Tables without such a column (checkpoints by `thread_id`, child rows of sessions): record their ids before the deletion and check them by id. Before the deletion assert at least one row per store that `seed_user_everywhere` promises.
- Pseudonym check: the `user_id` of the episode equals `UUID(HMAC(...))` of WS-09.17. Compute it inside a container, not from a secret in the test. Contact data is gone.
- `audit_verify` runs `compose exec -T <service> /app/docker/entrypoint.sh python -m solace_security.audit_runtime verify`. Without the entrypoint there is no key and it exits 1 (see 03.7).
- `delete_account`: `reauth` with `purpose="account_delete"`, then `DELETE` with `X-Reauth-Token`; expect 202 and the request id. Read the status as an admin: provision one before the deletion.
- After the deletion the user's token is revoked. Use admin or SQL from there on.
- `redis_keys`: read the password inside the container from its file. Keys may hold a session or thread id instead of the user id; collect those ids before.
- "Injected store failure": stopping memory-service tests a missing consumer, not a failing store. Keep it and say so; the store-failure case is in the services' realinfra suites (17.11, 15.13, 16.13).
- Strict has no LLM: chat gives templates, and memory, therapy, diagnosis and personality rows may need their own public routes to be seeded.
- Crisis text comes from `CRISIS_PHRASES` in `tests/e2e/crisis_phrases_e2e.py`; use its ids in reports.
- `pytest.mark.timeout(1500, func_only=True)`.

**Rulings to take:** kept data is exactly D-24's list; anything else left over is a failure. A foreign identifier answers 404, an unassigned clinician 403 (or 404 where the route hides existence): accept either, never 200 or 500.
**Hand-offs addressed to it:** none by id; use `handoffs.md:310`, `:348` and `:349` for long runs.
**Proof:** `tests/solace_testing`; then the file and all of `tests/e2e` in strict.

---

## WS-05.16 (ready-with-addenda; after 05.12 and 05.15's helpers; red run together with 05.15)

**Stale or wrong in the brief**
- **"after accepting -> 200" needs a new token.** `cns` is written at issuance (WS-08.13). After the consent, refresh or log in again; the old token stays blocked. Test both.
- **After a revocation the old token does not get 403.** WS-14.17 ends the sessions, and WS-08.13 puts them on the blacklist: REST answers **401**. Expect: old token 401; new login, then chat 403 `CONSENT_REQUIRED`. The open WebSocket closes with 4401 (WS-11.16).
- The WebSocket handshake without consent: an `error` frame, then close 4403 (WS-11.20). Not in the brief; add it, since bypass through the WebSocket is a bug-round focus.
- Required consents are **four**: `terms_of_service`, `privacy_policy`, `data_processing`, `ai_companion_disclosure` (WS-14.17), at the current document version (`"1.0"`).
- A refused crisis message must still carry `crisis` and page (WS-11.20). Add one hop: without consent, a crisis phrase gets 403 **with** resources, and one page follows. This is the safety half of the gate.
- `oauth_no_silent_link`: after WS-08.12 the callback redirects with `error=account_link_required` and a link code. Assert that, no token, and no row in `oauth_accounts`. Its `email` column is always NULL.
- RED hops: `POST /exchange` and the 302 do not exist before WS-08.10; today `/start` goes to the real Google URL. The helper must **refuse to follow any host other than `stub-oidc`**, or a test run calls Google.

**The gap that breaks every other journey (no owner):** once WS-11.20 lands, a user without consents gets 403 on every chat. `make_user` gives none, so **all** crisis, chat and privacy E2E suites turn red together. No brief covers it.
**Ruling:** this task adds `accept_required_consents(stack, user)` and makes `make_user(..., consents=True)` the default: accept, then log in. It ignores the 400 "Invalid consent type" for a type that WS-14.17 has not added yet. It must land **before** WS-11.20. [integrator] Make it a commit of its own (slice 05.16a) as soon as 08.7 and 05.13 are in: it needs neither 05.12 nor 05.15. 11.20 does not touch `e2e.py`. Cost if wrong: one parameter.

**Files (beyond the brief):** `tests/solace_testing/test_mvp_039_e2e_helpers.py`, `tests/solace_testing/test_mvp_039_crisis_helpers.py` (its fake API needs the consent route), new `tests/solace_testing/test_mvp_039_w3_consent_oauth_suite.py`.

**Dependencies.** To write: 05.12, 05.13, 05.15 (same `e2e.py`), 08.7 (W2, the last editor of `make_user`). To turn green: WS-14.17, 08.9 to 08.13, 11.16, 11.20. It does not need 05.15 in substance.

**Must know**
- `google_sign_in`: start through the edge (`site="auth"`), keep the `solace_oauth_state` cookie, take the IdP URL, call it **inside** the network (`exec` in `stub-oidc`, Python urllib without following redirects), then send the callback's path and query through the edge with the cookie. The callback host `auth.e2e.invalid` does not resolve.
- The cookie is `Secure` only when the callback URI is https; the overlay uses http, so it travels.
- Never print the Location, the code or a token; name the hop only.
- Also check: the callback **without** the cookie gives 400 `OAUTH_STATE_MISMATCH`; an unverified Google email gives `error=email_not_verified`.
- The dev run and the strict run have different first hops. Pin a `cause` per profile.

**Rulings to take:** consent is tested in both profiles, because `cns.ok = false` is refused everywhere; only a missing claim is allowed in dev.
**Hand-offs addressed to it:** none.
**Proof:** `tests/solace_testing`; the file in dev, then strict; then all of `tests/e2e` in dev, since `make_user` changed.

---

## Work no task owns

- **`make_user` without consents** breaks every E2E chat journey when WS-11.20 lands. Proposed: 05.16, landed before 11.20.
- **Producer and consumer checks of `user.erasure.completed`**: in no service brief. [integrator] each service's own erasure task (see 05.14).
- **The Postgres TLS files on the strict host**: no brief creates them beside the rendered secrets. Proposed: 03.8.
- **`exec` into a container after 03.7** has no secrets. WS-03.16 (backup commands), WS-09.16's nightly job and WS-04.12 use `exec` or `run`: `run` goes through the entrypoint, `exec` does not. Hand it to those three.
- **Removing the W3 entries from `tests/e2e/expected_failures.yaml`** at the end of phase B: a W3 twin of WS-05.F2. No task has it.
- **Volumes after 09.10, 14.14 and the other amended slots**: every database at head must be recreated (`docker compose down -v`); the schema check cannot see it.
- **Wave exit "strict boots from /run/secrets"** is proven locally with generated files and with a throwaway SOPS file. The proof on the AWS host stays open until X-01 and X-07; it needs one line in the W3 exit note.
- CLAUDE.md lines to update by the controller: "Dev and test must boot with the compose defaults" (03.7) and the Secrets Manager pattern (D-07 chose SOPS).

# Area: events-auth-audit


Checked read-only on 2026-12-23 against `fc83e0e`, the held patches (WS-09.7, 09.8) and the running lanes `ws06f1` (WS-06.F1), `ws075` (WS-07.5), `ws048` (WS-04.8). No test was run and no container started. A few claims come from importing a module or trying a regular expression in a throwaway process; two PostgreSQL claims come from the source of `rewriteHandler.c` (release 16), not from a database. Every "Ruling" is a proposal until the controller ledgers it.

## Order and shared files

| File | Order |
|---|---|
| `src/solace_events/{postgres_stores,publisher,dead_letter,service_plane}.py` | **WS-06.F1** (W1, running), WS-06.F2 (W1), then 06.11, then 06.12 |
| `src/solace_security/middleware.py`, `auth.py` | **WS-07.5** (W1, running), then 07.8, then 07.12 |
| `src/solace_security/audit.py` | 09.9, then 09.11 ([integrator] 04.10 no longer edits it) |
| `src/solace_security/audit_runtime.py` | 09.11, 09.12, 09.16 |
| `src/solace_security/phi_protection.py`, `runtime/logging.py` | 09.13, 09.14 |
| `runtime/http.py` | WS-11.4 (W1), WS-04.9 (W2), then 09.14 |
| `src/solace_security/phi_codec.py` | 09.7, 09.8 (held), then 09.17 |

- **Can start now, as held work:** 09.9, 09.10, 09.13, and 09.17 on top of the two held patches. They share only the suite `tests/solace_security`, no file.
- **Critical path:** 09.9 and 09.10 (parallel), 09.11, then WS-04.10 and WS-14.13, which hold most of phase B. Give 09.11 a place as soon as both are green.
- **Missing in `schedule_dag.json`:** 04.10 after 09.11; 05.14 after 06.11; 06.11 after 06.F1; 07.8 and 07.12 after 07.5; 09.14 after 11.4 and 04.9; 09.17 after 09.7 and 09.8. The edge 09.9 to 09.10 is order only: drop it.
- **Commands.** The PowerShell lines and `checkpoint.ps1` are stale. Use the commands in CLAUDE.md, one process for each `tests/realinfra/<dir>`, with `SOLACE_REQUIRE_REALINFRA=1`. Checkpoint: `.venv/bin/python docs/mvp/exec-state/tools/mvp_exec.py checkpoint "<task>:head"`.
- **Async fixtures in real-infra files.** The 09.11 and 09.16 briefs write `@pytest.fixture async def su(...)`. That connection lives on another loop than the test. Use `@pytest_asyncio.fixture(loop_scope="session")`. Tests need no marker.
- `tests/realinfra/phi-codec-audit-llm/` does not exist. 09.10 creates it; no `conftest.py` or `__init__.py` is needed.

---

## WS-06.11 (ready-with-addenda; after WS-06.F1)

**Stale or wrong in the brief**
- **It deletes a crisis page that was not sent yet.** `erase_user_events` as written removes every outbox row except two types, also `PENDING` ones, and the unresolved dead letters. A user who writes a crisis message and deletes the account during a Kafka outage would page nobody. Two other scouts found the same. See ruling 1; the brief's real-infra test must change with it.
- The Files list lacks the in-memory stores. `InMemoryOutboxStore`, `InMemoryIdempotencyStore` and the Protocols `OutboxStore`, `IdempotencyStore` are in `publisher.py`; `DeadLetterStore` and `DLQStore` are in `dead_letter.py`. `InMemoryIdempotencyStore._seen` holds no time: store one, or `purge` cannot work.
- `event_type <> ALL($n)` is NULL for a dead letter without an event type (malformed message), so the row would survive the erasure. Write `(event_type IS NULL OR event_type <> ALL($n::text[]))`.
- "lists it in `background_tasks()`": put it in `long_running_tasks()` as `retention_purger` (that also fills `background_tasks()`), so that a dead purge shows on `/live`. Its loop must survive every store error, as `DLQReaper._loop` does. A disabled plane starts none.

**Files:** the brief's, plus `src/solace_events/publisher.py`, `dead_letter.py`. Pinned task sets to extend by `retention_purger`: `tests/solace_events/test_mvp_353_event_metrics.py:499`, `test_mvp_028_events_enabled_and_bootstrap.py:220`, `tests/bootstrap/test_mvp_332_w1_wiring.py:203`. The fake planes in the notification tests need nothing.

**Real dependencies:** WS-06.10 (done). **WS-06.F1 (W1) really has to land:** it wraps every store call in `_connection(self._pool)` with time limits; the new methods must use it, never `self._pool.acquire()`. WS-06.F2 shares files only. No W2 task. Waiting for this: WS-14.13, 05.14, 14.16, 11.18, 12.12, 13.14.

**Must do**
- Outbox: `WHERE source_service = $1 AND aggregate_id = $2` (`aggregate_id` is the user id, `OutboxRecord.from_event`). Dead letters: the plane's groups plus `outbox:<service>`, `user_id = $1`.
- **Order inside `erase_user_events`:** dead letters first, then the outbox, then both once more. The reaper can hold a claimed dead letter in memory and write it back into the outbox between the two deletes.
- Purge in batches (`DELETE ... WHERE id IN (SELECT id ... LIMIT 1000)`, repeat until fewer come back). One large DELETE would hit the 12 s limit of 06.F1 and never finish.
- `purge_published` acts on `status = 'PUBLISHED' AND published_at < ...` only. `FAILED` outbox rows are purged by nobody and hold a payload: in the same run, before the dead letters, delete the `FAILED` rows whose dead letter (same `event_id`, group `outbox:<service>`) is resolved and older than 30 days.
- First run about a minute after the start, with some jitter: nine services boot together.
- Stop it in the first step of `_stop_parts`, next to the reaper.
- `erase_user_events(user_id)` finds the plane with `get_service_event_plane()`. No plane, or several: let `EventPlaneNotStartedError` out. 14.13 turns it into a retry.

**Change the brief's real-infra test:** `use_mock=True` sends within 100 ms, so wait until the user's rows are `PUBLISHED` before the erase; give the dead letter a non-crisis type or `resolved=True`. Then `deleted == 2` holds. Add: a `PENDING` crisis row (write it with `PostgresOutboxStore.save`, no poller) survives; so does an unresolved crisis dead letter; a dead letter with `event_type` NULL and the user's id goes; another service's rows stay; a second call returns 0.

**Rulings to take**
1. `erase_user_events` keeps outbox rows of `safety.crisis.detected` and `safety.escalation.triggered` in status PENDING, PUBLISHING or FAILED, and unresolved dead letters of those types; it logs a WARNING with the count only. The normal retention removes them 7 days after sending or 30 days after resolution - a clinician must still be paged - cost if wrong: a row with a user id and category codes lives up to 7 days longer than the 24 h of D-24. Add this to X-06 for the legal review. [integrator] The repeat of the erasure (WS-14.F3, 1 h and 23 h later) calls `erase_user_events` again and removes such a row once it is `PUBLISHED`; only one that is still unsent stays.
2. The ledger `processed_events` keeps 30 days although some topics keep 90 - the safety and users topics keep 7 days, so no crisis event can run twice - cost if wrong: a replay counts old events twice in analytics.

**Hand-offs addressed to it:** none by id. `handoffs.md:179` (FAILED rows whose DLQ write failed): such a row stays; report the count, do not purge it.
**Proof:** `tests/solace_events`, `tests/realinfra/event-plane`, `tests/integration`, `tests/bootstrap`, `tests/realinfra/notification-alert-delivery`, notification and analytics suites.

---

## WS-06.12 (ready-with-addenda; after WS-06.11)

**Stale or wrong in the brief**
- **`test_mvp_054_validation_errors_lose_their_input_values` is no RED.** `safe_error_message` already reduces a pydantic `ValidationError` to a count and locations (`errors.py:102-109`). The open case is another exception that carries the text: `RuntimeError(f"rejected: {validation_error}")`, and asyncpg's `DETAIL:` line. Write the RED for those two. Cut the text at the first `input_value=`, `'input':`, `DETAIL:`, `CONTEXT:` or `Failing row contains`, then truncate.
- **Not every event is a pydantic model.** `test_mvp_028_publish_takes_an_event_of_another_import_root` publishes an object that has only `event_type`, `user_id`, `metadata` and `to_dict()`. `model_copy` fails on it. Redact the **payload dict**: `redact_payload(event_type, payload) -> tuple[dict, list[str]]`, applied to `record.event_payload` right after `OutboxRecord.from_event`. Keep `redact_free_text(event)` for direct mode; it returns an object without `model_copy` unchanged.
- **The table lets a diagnosis through.** The W3 exit criterion says that no payload holds a diagnosis, but `diagnosis.completed` carries `condition_name` and `condition_code`. Add both, for primary and differentials: `"redacted"`. Analytics reads only `severity` and `stepped_care_level` (`consumer.py:316-326`).
- `user.deleted.reason` is free text by type. Keep it only when it matches `[a-z0-9_.:-]{1,64}`, else `"redacted"`.
- A blank `escalation_reason` stays blank: notification reads a non-blank unknown reason as "not classified" and a blank one as "none reported" (`crisis_paging.py:100-103`).
- `DeadLetterRecord.from_failed_event` and `increment_retry` store `str(error)` and a traceback. Only analytics uses them today, and WS-18.9 (W2) removes that call. Use `safe_error_message` and `stack_trace=None` there: declare `dead_letter.py`, and `tests/solace_events/test_dead_letter.py:131`, which pins `"Test error"` and now reads `"<Type>: Test error"`.

**Files:** the brief's, plus `src/solace_events/dead_letter.py`. `solace_clinical` does not import `solace_events`, so a module-level import is safe; do not wrap it in `try/except`. **Pinned tests that break,** because they compare a published payload with `ev.to_dict()` whose indicator is `synthetic_indicator` (it becomes `uncategorized`): `tests/solace_events/test_mvp_051_dlq_reaper.py:535` and `tests/realinfra/event-plane/test_mvp_132_outbox_same_transaction.py:86, 159`. Declare both. Give their `_crisis()` a real category code; do not weaken the comparison. Look for the same pattern in tests that land before this task. `services/user-service/tests/test_events.py:108` tests the domain event and stays.

**Real dependencies:** 06.11 (same stores), WS-12.2 (done). No W2 task. Producers send codes already (WS-16.F1 done, WS-12.10 and 10.3 in W1); this is the net below them.

**Must do**
- The function is total: any wrong type in the payload is replaced by the rule's fixed value, never an exception. Property test: every event type, every table path set to `None`, `7`, `{}`, a list of dicts.
- Count and log once per event: field paths only, with `[*]` instead of an index.
- Redact before the `publish` with `conn=` writes, on the same path.
- **Test the effect on paging:** a crisis event with free text still gives a page with the same level, categories and "not classified" line as before. Use the notification suite's own handler test.

**Rulings:** redaction in the outbox publisher and not in the schema - a validator would reject a crisis event - cost if wrong: one more place. Types without a rule pass unchanged; a test lists all `EVENT_REGISTRY` types with their `str` fields, so that a new free-text field is a decision, not an accident.
**Hand-offs:** none. **Proof:** `tests/solace_events`, `tests/realinfra/event-plane`, notification, safety, diagnosis, therapy, user and analytics suites, `tests/integration`, `tests/contracts`.

---

## WS-07.8 (ready-with-addenda; after WS-07.5)

**Checked and right:** 07.1, 07.4, 13.3 and 05.2 are done. Slot 015 has the columns and checks as described; both tables have no RLS and `solace_app` reads them.

**Stale or wrong in the brief**
- "middleware.py:266-270" is now 377-382.
- The principal test must be stricter: the clinician branch needs `token_type is TokenType.ACCESS` **and** `via_service is None` **and** the role.
- The generic `_insert` helper writes `x-<12 hex>` into every NOT NULL text column without a default. On `users` that is `password_hash`, `display_name` and `encryption_key_id`, which fits. If WS-14.10 or 14.11 changed that, use the seven columns of `seed_user` in `tests/realinfra/accounts-roster-consent-erasure/conftest.py`.

**Files:** as in the brief. New files only for tests; no pinned test breaks.

**Real dependencies:** none open in code. **WS-07.5 (W1) holds `middleware.py` now.** No W2 task has to land. Waiting for this: 14.20, 15.14, 16.14, 17.12, 18.14.

**Must do**
- `acknowledged_recent_episode`: `WHERE user_id = $1 AND acknowledged_by = $2 AND acknowledged_at > now() - make_interval(hours => $3)`. Do not filter by `status`: after a rise the episode is open again and the acknowledgement stays as history (`episodes.py:32`). Use the database clock.
- A non-UUID clinician id gives False without a query. A failed query raises: it must never answer True, and never fall back to "allowed". The runtime turns it into a 500 without text.
- No cache: a removed assignment must work at once.
- Without a pool, use `ConnectionPoolManager.acquire("default")`, imported inside the method (the security package must not import infrastructure at module level).
- `can_access_subject` is **async**. The WS-17.12 brief patches it with a plain lambda; its section must await it.
- `authorize_subject` is called in an `async def` handler or async dependency. In a sync one the RLS user is set on a copied context and lost. Say so in the docstring.
- Log a refusal with ids and `reason` only (`unassigned`, `role`, `not_a_uuid`).

**Rulings**
1. Acknowledging by the e-mail link gives no access, because `acknowledged_by` stays NULL (ruled in WS-13.4) - who clicked is unknown - cost if wrong: that clinician signs in and acknowledges again. Tell the runbook owner.
2. After an erasure the episode holds a pseudonym, so the 72 h access ends. That is right.

**Hand-off to tick:** `handoffs.md:136` (pass `max_level` and `status`).
**Trap:** an assigned clinician passes for **every** verb. Deleting a patient's data must never go through `authorize_subject`. [integrator] Who may delete follows each brief: only the user in diagnosis (16.14, D-21 line of its brief), the user or an admin in therapy (a pinned test) and memory (17.12). (the therapy scout found this for `DELETE /user/{user_id}`).
**Proof:** the two new files, `tests/solace_security`, `tests/realinfra/service-auth-authz`.

---

## WS-07.12 (ready-with-addenda; after WS-07.8)

**Checked and right:** `TokenPayload` ignores unknown claims today, so the RED is as described. `resolve_locale(None)` is `en-US`.

**Addenda**
- The obo path is `_obo_user` in `middleware.py`; it passes no locale, so `None` comes from the default. Add the assertion through `get_current_user` with a real obo token; the brief tests only `create_service_token`.
- A `loc` that is not a string makes the whole token invalid (401), as every other malformed claim does (MVP-317). Keep that: the issuer (08.21) always writes a string. Add the case to the test. Do not coerce it.
- Do not log the claim.

**Files:** as in the brief. **Real dependencies:** none open. Lane order: WS-07.5, then 07.8 (same files). WS-08.21 (issuer) is not needed. Waiting for this: 11.21, 15.23.
**Hand-off:** `handoffs.md:104` (the 429 body stays en-US) names this task and 11.21. The code is in `rate_limit.py::_over_limit_body`, which WS-11.3 (W1) also changes. **WS-11.21 does it**; its section already lists the file. Do not tick it here.
**Proof:** `tests/solace_security`, `tests/integration`, `services/orchestrator_service/tests`.

---

## WS-09.9 (ready-with-addenda; can start now)

**Checked and right:** the eight hashed fields, the link-only check, the per-process tip and the missing event types are as described (`audit.py:134-155, 250-261, 609-624, 700`). No service uses these classes.

**Addenda**
- **Shared tip.** Reading `get_latest_hash()` under the logger's own lock does not help two loggers in two threads: each has its own lock. Put one lock on the store (`InMemoryAuditStore.chain_lock`, an `RLock`) and let `AuditLogger` use it when the store has one. Add a test with two loggers and two threads.
- When `get_latest_hash()` raises inside `log`, use the last known hash and log the error type. `test_rehydrate_survives_store_read_error` pins only the constructor. Its log line writes `error=str(exc)`: change both to `error_type`.
- `test_audit_chain.py:372` builds an `AsyncAuditStore` without `iter_range`. So `iter_range` is a normal method that raises `NotImplementedError`, not an abstract one, in both base classes.
- `InMemoryAuditStore.verify_chain` stays link-only (`test_audit_chain.py` pins it). Only `verify_integrity` recomputes. It must return False for an unknown id, a reversed range, and for one event with a wrong hash.
- `model_dump(mode="json")` raises for a value in `details` that JSON cannot hold. Let `log` raise before it stores: an event that cannot be hashed must not enter the chain.
- `PostgresAuditStore.initialize()` raises before it imports or connects. Remove the DDL constants with it: `CREATE_TABLE_SQL` describes another `audit_events` than slot 011.
- **Take the audit half of SEC-4 here** (`handoffs.md:66`): `validate_hmac_key_for_environment` refuses in `production` only. Use `is_strict_environment()` from `.production_guards`, with a RED for staging. [integrator] 04.10 no longer lists it.

**Files:** `src/solace_security/audit.py`, the new test file, `tests/solace_security/test_audit.py` (staging case).
**Real dependencies:** none. **Rulings:** none needed. **Proof:** `tests/solace_security`, `tests/integration`, `tests/test_syntax_and_imports.py`.

---

## WS-09.10 (ready-with-addenda; can start now)

**Wrong in the brief**
- **Its first test cannot pass.** Slot 011 creates `ON UPDATE` and `ON DELETE ... DO INSTEAD NOTHING`. PostgreSQL then drops the statement while rewriting it, before the executor checks privileges. So `UPDATE` and `DELETE` by `solace_app` give `UPDATE 0`, not `InsufficientPrivilegeError`. Test instead: `has_table_privilege('solace_app', 'audit_events', p)` is false for UPDATE, DELETE and TRUNCATE; both statements change no row; `TRUNCATE` does raise `InsufficientPrivilegeError`. Then drop both rules as superuser in a scratch database (`pg_migrated.create_database`) and show that `solace_app` gets the privilege error.
- **A long request id would stop an audit row.** The runtime accepts `X-Request-ID` of up to 128 characters (`http.py:82`), and the column is `VARCHAR(64)`. Anyone could then keep an access out of the trail. Make `request_id` and `correlation_id` `VARCHAR(128)`.

**Must know**
- Slot form: start both functions with `if not _is_postgres(): return`; change only the first docstring line and the two unused-import comments. `test_mvp_041_slot_chain.py` pins the rest.
- `downgrade()` drops the table (its rules, trigger and indexes go with it), then the function.
- No foreign key on `subject_user_id`: a hard delete of a user must not touch the trail. No column named `user_id`, so the RLS audit does not ask for a policy.
- `INSERT ... ON CONFLICT` fails on a table with an UPDATE rule. Hand that to 09.11 and to every later writer.
- `test_mvp_041_audit_events_is_append_only_when_present` in `tests/migrations/test_chain_real_pg.py` stops being empty here. It should pass unedited.
- **After it lands, every database at head must be recreated** (`docker compose down -v`): the revision id does not change, and the schema check cannot see the new table.

**Files:** `migrations/versions/011_audit_trail.py`, new `tests/realinfra/phi-codec-audit-llm/test_mvp_091_audit_events_schema.py`.
**Real dependencies:** 02.3, 05.2 (done). Not 09.9. It shares `tests/migrations` with the W2 slots 012 to 021 and with 14.14: land one at a time and run all of `tests/migrations` after each.
**Ruling:** keep the rules beside the privileges although they hide an owner's UPDATE without an error - D-10 names them, and three later briefs drop them by name - cost if wrong: replace them with a raising trigger.
**Hand-offs:** closes the tracker note from WS-02.3 (revoke). **Proof:** the new file; all of `tests/migrations`.

---

## WS-09.11 (ready-with-addenda; after WS-09.9 and WS-09.10)

**Stale or wrong in the brief**
- "Add a RED case that a strict runtime without the key refuses to start" is about `required_secrets_for` in `bootstrap.py`, which is **WS-04.10**. This task proves its half: `configure_service_audit` raises `AuditConfigError` for a missing, blank or short key, in every environment.
- `AUDIT_HMAC_RETIRED_KEYS_JSON` is in no compose file and not in `env-contract.yaml`. Read a blank value as "no retired key", as 09.8 does. See "Work no task owns".
- `_BrokenPool.acquire(self)` takes no argument, but the writer must pass a timeout. Change the double to `acquire(self, **_kw)`.
- Strictness is a service's own environment OR the bare one. Add `strict: bool | None = None` to `configure_service_audit` (strict = argument OR `is_strict_environment()`). 04.10 passes `spec_is_strict(spec)`, and its stubs need `**kw`.

**Files:** as in the brief. Do **not** export `audit_runtime` from `solace_security/__init__.py`: 09.16 runs it with `-m`, and it would load twice.

**Real dependencies:** 09.9 (event types), 09.10 (table), 04.3 (done). No W2 task.

**Must do**
- **One hung writer must not stop all services.** All writers wait for one advisory lock. In the transaction: `SET LOCAL lock_timeout = '2s'`, `statement_timeout = '3s'`, `idle_in_transaction_session_timeout = '5s'` (so the server frees the lock of a dead client). Acquire with a 2 s timeout. The whole `audit()` call, with retries, ends within **5 s**. Real-infra test: hold the lock in another session; `audit()` returns in time, the counter rises, and the next write works.
- Open the transaction with `isolation="read_committed"`. Under repeatable read the snapshot is older than the lock, and two writers read the same tip.
- Run the write in its own task with a strong reference and shield it. A client that hangs up cancels the request; the row must still land. `audit()` lets `CancelledError` out and swallows everything else.
- **No input may lose a row.** Before the INSERT cut every bounded text to its column, replace NUL and lone surrogates, and turn a `subject_user_id` that is not a UUID into NULL with `reason_code="subject_not_a_uuid"`. A path parameter comes from the caller.
- No `ON CONFLICT` (see 09.10). `nextval` leaves gaps after a rollback; a gap is not an error.
- `AuditSettings` errors can quote the value: raise `AuditConfigError` with a fixed text `from None`. Keep keys out of `repr`: no plain dataclass for `AuditKeyring`.
- **Gauges:** a new `Gauge` exports 0. Eight services import this module, but only one verifies, so seven would report "chain broken" for ever and fire WS-04.12's alert (`min(...) == 0`). Set both gauges to NaN at creation. Create them with the reuse helper of `solace_events/metrics.py`, so that a second import is harmless.
- Log `audit_unconfigured` once per process, not per call; the counter counts every call.
- [integrator] Add `async def bounded(awaitable, *, seconds: float = 1.0) -> None`: it runs the awaitable as its own task, keeps a strong reference, waits with `asyncio.wait(..., timeout=seconds)` and never cancels it. 13.15, 15.15 and 16.14 each need exactly this so that an audit never delays a page or a crisis reply; they call `await bounded(audit(...))`, so their tests can still patch `audit`.
- Never call `audit()` while holding a pooled connection: with 8 connections, 8 requests that each want a second one block each other. Put it in the docstring.

**Add to the tests:** a 200-character action and a 128-character request id are stored; blank retired JSON; a deleted last row verifies as ok (a known limit, see 09.12).
**Rulings:** a failed write never fails a request, and shows as CRITICAL plus a counter - a page or a login must not depend on it - cost if wrong: a missing row, with an alert.
**Hand-offs:** its half of `handoffs.md:48`; 04.10 ticks it.
**Proof:** `tests/solace_security`, `tests/integration`, `tests/realinfra/phi-codec-audit-llm`.

---

## WS-09.12 (ready-with-addenda; after WS-09.11)

**Stale or wrong in the brief**
- **Call `subject(request)` after the `yield`.** WS-17.14 sets the subject inside the handler. The brief implies this and does not say it. Wrap it: an exception there gives no subject, and the row is still written.
- FastAPI is 0.133: the code after a `yield` runs **after the response was sent**. That is what we want: the audit never delays an answer. Do not use `scope="function"`.
- A 403 from a dependency that runs **before** this one is never seen. Adopters put it first: `dependencies=[Depends(audit_phi_access(...))]` on the route or router, because FastAPI solves those before the parameters. Write it in the docstring and test it with a second dependency that raises 403.
- A 401 from `get_current_user` is not audited: there is no actor. "401 is DENIED" covers only a 401 raised in the handler.
- An invalid body raises `RequestValidationError` inside the dependency: record 422, not 500.
- A handler that returns `JSONResponse(status_code=...)` is recorded with the route's declared status. The dependency cannot see it; say so.
- `metadata["via_service"]` counts only for a `SERVICE` token.
- `Request` and `AuthenticatedUser` must be module-level imports: the file uses postponed annotations.

**Files:** as in the brief. **Real dependencies:** 09.11 (same file), 07.2 and 07.4 (done). 07.8 is not needed.

**Verifier**
- It must survive an exception from `verify_chain()`: log the type, set the gauge to NaN (unknown, not "broken"), try again after at most 5 minutes.
- Keep the last tip (sequence and hash) in memory. When the new tip is lower, or that row is missing or changed, set the gauge to 0 with reason `tip_regressed`. The table alone cannot show that its last rows were deleted - cost if wrong: one false alert after a restore.
- Wait on the event, not in a plain sleep, so that a stop is immediate.

**Unowned until now:** nobody starts `audit_chain_verifier`. CR-8 gives it to WS-04 "in user-service only", but the 04.10 brief does not have it. WS-14.18 has it now: three lines in `services/user-service/src/main.py` (`register_background_task` first, then `register_shutdown`).
**Proof:** `tests/solace_security`.

---

## WS-09.13 (ready-with-addenda; can start now)

**The brief misses how the chain works today.** `redact_credentials` in `src/solace_infrastructure/runtime/logging.py` runs **before** the sanitizer and turns every exception, UUID, Decimal and datetime into its `repr` text. So the brief's rules for value types never apply in a service, and `KeyError('Jane Roe')` under an unknown key arrives as a two-word string and passes. Change `_redact` in `logging.py`: an exception without a linked validation error becomes `"<Type>: [REDACTED]"`; UUID, date and time, Decimal and Enum become their plain text.

**Files to declare**
- `src/solace_security/phi_protection.py`, `src/solace_infrastructure/runtime/logging.py`, the new test file.
- `tests/bootstrap/test_mvp_180_logging.py`: line 257 pins `"RuntimeError: startup step failed"` and line 113 `"postgresql://[REDACTED]@db"` in `exception`. The new rule gives `RuntimeError: [REDACTED]` and `ConnectionError: [REDACTED]`. Assert those, and keep the assertions on the frames and the password. Line 331 (`event`) stays as it is.
- `tests/solace_security/test_mvp_180_sanitizer_reentrancy.py`: `_log_once_from_inside_sanitize_dict` and `test_the_guard_is_reset_when_sanitizing_raises` patch `PHISanitizer.sanitize_dict`. Patch `LogEventSanitizer.sanitize_event`. The last one expected the exception to come out; now it must not, and the guard must still be reset.
- Must stay green unedited: `tests/bootstrap/test_if01_audit_hardening.py`, `test_phi_protection.py`, `test_ws09_f2_*`, `test_ws09_f3_*`.

**Corrections to the policy**
- **Keep the `phi_detected` counter.** The brief switches detection logging off; four cases of the re-entrancy file pin the DEBUG counter, and the guard already stops the recursion. Build the event sanitizer from `_structlog_sanitizer` (tests and the strict self-test replace that object).
- Building it can raise on bad `PHI_*` settings, and that must stay fatal at start. Only the work on one event is wrapped.
- **On an internal error do not return the raw event text:** it can hold PHI. Return it only when it is code-like, else `"log_event"`.
- `event` keeps PHI masking and also gets the database rule: cut from `DETAIL:`, `CONTEXT:`, `QUERY:` or `Failing row contains`. asyncpg and asyncio put that text into the message itself (A-2). `str()` of an asyncpg error has a newline before `DETAIL:`.
- `redact_error_text`: a text that starts with `N validation error(s) for X` keeps only that line. Models with `hide_input_in_errors` print `Value error, <input>` without the `input_value=` marker (A-1).
- Kept as they are, in free-text and prose rules: `N validation error(s)[ for X][:]`, `[REDACTED...]` and `[withheld: ...]`. Two tests of the hardening file pin the first under `detail`. Sanitizing twice must change nothing.
- Containers under safe, error or unknown keys recurse with each child's own key; list items use the parent's rule. Then `error={"error_type": ..., "validation_errors": [...]}` stays, as pinned.
- Add `ctx`, `loc` and `errors` text to the free-text keys (A-1: an `errors()` dict spread at the top level).
- Tracebacks: also keep `^~` marker lines, `[Previous line repeated ...]` and the `|` and `+` prefixes of exception groups. Every line of a message is redacted, not only the first.
- Sensitive keys: match plurals (`emails`, `phones`) and camel case (`clientEmail`). The old substring rule caught them; whole tokens do not.
- `reason` is a free-text key, so the start-up diagnosis would vanish. Keep `reason` for the events `event_plane_config_refused` and `phi_codec_config_refused` (WS-04.8), whose text is fixed and names variables only. Read `violations` and `hint` the same way, as the brief does.

**Tests to add:** the four A-1 shapes and A-2 through `configure_service_logging` with `capsys`, for structlog and stdlib; short names in an exception (`KeyError("Jane Roe")`); a 64 KB value under every key class in less than 0.5 s; the processor applied twice.
**Real dependencies:** none. WS-04.9 and 11.4 change `http.py`, not `logging.py`. No W2 task.
**Rulings**
1. Exception messages leave the logs in every environment; type, frames and source lines stay - a message can quote a patient - cost if wrong: harder debugging, and `error_type` plus the raise site remain.
2. An unquoted short text under `error` still passes. The services remove `str(exc)` themselves (15.15, 16.14, 18.13): about 260 log lines do it today - cost if wrong: a gap those tasks close.

**Hand-offs to tick:** `handoffs.md:36`, `:37`.
**Proof:** `tests/solace_security`, `tests/bootstrap`, all nine service suites (some start the real chain), `tests/integration`.

---

## WS-09.14 (ready-with-addenda; after WS-09.13, WS-11.4 and WS-04.9)

**Wrong or incomplete in the brief**
- **Do not make the licence and health-plan patterns case-sensitive.** The UUID rule alone fixes all four tests (321 of the 20,000 UUIDs are changed today: 284 licence, 22 card, 15 health plan). Case sensitivity would show `d1234567` in a patient's text and break many pinned tests (`a1234567` in the re-entrancy file, `CLINIC\d1234567` in the F3 file).
- **"Drop matches that overlap a UUID" can show a phone number:** a match that starts in the UUID and runs into the next number would be dropped whole. Instead replace each UUID by 36 NUL characters, detect on that text, and put the UUIDs back. Positions stay the same.
- A UUID directly before `@` or `%40` is an e-mail address and is masked as today. The rule holds only for a UUID that does not follow a letter, digit, `_`, `%`, `.`, `+` or `-`, and is not followed by a letter, digit, `_`, `-` or `@`.
- **Two other places search the raw patterns:** `_looks_like_phi` in `runtime/http.py` (it replaces 1.5 % of good request and turn ids) and `_safe_key` in `runtime/logging.py`. Export `blank_uuids(text)` and call it in both. Keep the names `_load_phi_key_patterns` and `_phi_key_patterns`: tests patch them.

**Files:** `phi_protection.py`, `runtime/http.py`, `runtime/logging.py`, the new test. Pinned, expected to change:
- `test_mvp_180_sanitizer_reentrancy.py::test_two_hundred_uuid4_request_ids_all_log` asserts that the seed gives a flagged UUID. Now `expected == ids`.
- The kind `uuid` in `test_operational_values_read_exactly_as_before` (F2 and F3 files) and in `test_generated_values_with_leading_zeros_read_as_before` compares with the old mask. For that kind the result must equal the value.

**Real dependencies:** 09.13. `http.py`: WS-11.4 (W1, makes `mint_id` public) and WS-04.9 (W2) come first.
**Must do:** add tests for UUID then phone, UUID then card number, UUID as a dict key, upper-case UUIDs, and an inbound turn id that was replaced before (`b1504008-d310-4e84-bacb-e41e216706e9`) and now is not.
**Ruling:** no case change - privacy before readability - cost if wrong: a few short ids such as `a1234567` stay masked.
**Proof:** `tests/solace_security`, `tests/bootstrap`, `services/orchestrator_service/tests`.

---

## WS-09.15 (blocked until the eight adoption tasks have landed)

**What it waits for (all hard: the test reads their files):** WS-04.8, 10.10, 14.10, 15.8, 16.8, 16.9, 17.5, 18.4 (W2) and WS-12.12 (W3; [integrator] only its codec half). Write the test now; it stays red until then. Today seven of the eight files exist, `checkpointer.py` does not, and none imports the codec. The two legacy users are `safety_service/src/main.py:173` and `diagnosis_service/.../postgres_repository.py:207`.

**Stale or weak in the brief**
- There is no ledger line `Wave 2 start tree=`. Take the RED from a commit before the adoption: `git archive fc83e0e | tar -x -C <scratch dir>`, copy the test there and run it. That writes nothing to the repository.
- An import proves nothing: a type hint is enough. Also require that each adopter calls `.encrypt(` and `.decrypt(` on something.
- The import test misses `from solace_security import phi_codec`. Accept both forms.
- `ADOPTERS` lacks W3 adopters: add `services/therapy_service/src/infrastructure/redis_session_repository.py` when WS-15.16 has landed.
- Skip `config_service` as the brief does (D-19).

**Files:** the new test only. **Model:** sonnet is enough.
**Rulings:** adding to `ADOPTERS` needs one ledger line (CR-10).
**Known gap it does not lock:** the last 20 messages in Redis (memory tier 2) are clear text for up to 4 hours, with no owner.
**Proof:** `tests/solace_security`. Mark MVP-055 fixed only with the raw-SQL proof of every lane.

---

## WS-09.16 (ready-with-addenda; after WS-09.12)

**Stale or wrong in the brief**
- **`docker compose exec` gets no secrets after WS-03.7.** The entrypoint exports `AUDIT_HMAC_KEY` and `POSTGRES_PASSWORD` from files, and `exec` skips it. The command in a container is `exec -T user-service /app/docker/entrypoint.sh python -m solace_security.audit_runtime verify`. Put it in the module docstring; tell WS-05.15, CR-13 and WS-04.12.
- The real-infra helper takes `dsn.password` as it is: `unquote` user, password and database, as `cpm_default` does.
- `su` needs the session loop (see the top).
- The CLI proves nothing for an empty table: it exits 0 with `checked` 0. Print `checked` and `tip_seq` on stderr and add the case to the unit test.

**Split:** the CLI, its tests and the textfile are built now, without AWS. **What waits** (W4, CR-13 and WS-04.12): the host timer, the volume `solace_textfile_metrics` and the alert.

**Must know**
- `structlog` prints to stdout by default, also from the pool. The `__main__` block sets stderr before anything runs. `main()` called in a test prints more lines; the tests read the last one.
- Import `ConnectionPoolManager` inside the function. It must not pull in `runtime.bootstrap`, which after 04.10 imports this module by name.
- In strict the pool checks TLS and the role as a service does. Any failure is exit 1 and `first_bad_seq: null`, with the exception's class on stderr.
- `reset_audit_runtime()` also on the failure path.

**Files:** as in the brief. **Real dependencies:** 09.11; 09.12 only because of the file. 02.6 and 05.2 are done.
**Proof:** the two new files, `tests/solace_security`, `tests/realinfra/phi-codec-audit-llm`.

---

## WS-09.17 (ready-with-addenda; on top of the held WS-09.7 and WS-09.8)

**Checked and right:** the formula equals `PHICodec.search_hash` in the held patch (`purpose + "\x1f" + value`, HMAC-SHA256, the salt's raw UTF-8 bytes). Compose gives the salt to notification-service.

**Addenda**
- **Strictness:** `crisis_pseudonym(user_id, *, strict: bool | None = None)`; strict = argument OR `is_strict_environment()`, as in `get_phi_codec`. WS-13.14 asks for it: notification can be strict through its own variable. Import the function from `solace_security.production_guards`, as the module already does.
- Use the same length rule as the constructor: `len(salt.strip()) < MIN_SEARCH_SALT_SIZE`, but hash the **unstripped** bytes, or the two results differ for a salt with a space at its end. Test exactly 16 bytes and a salt with a trailing space.
- Check the length on every call, also with a cached salt: a lax call first and a strict one later must raise.
- Do not cache a failure. Read the settings outside the `except` block (or `from None`), with `hide_input_in_errors=True`: a chained error must not hold the salt.
- A non-UUID raises `ValueError` with a fixed text; `UUID()` quotes nothing, but do not add the value.
- `_utf8()` and the `.env` behaviour of the module (undecodable file, `PHIConfigError`) apply here too.

**Files:** `src/solace_security/phi_codec.py`, the new test.
**Real dependencies:** WS-09.7 and 09.8 (both built and held). It can be held with them. 04.8 is not needed. Waiting for this: 13.14; 12.12 may use it.
**Ruling:** changing the salt changes every pseudonym, so it never rotates (same rule as the e-mail index) - cost if wrong: old crisis records of an erased person can no longer be linked to each other.
**Hand-offs:** none. **Proof:** `tests/solace_security`.

---

## Work no task owns

- **Start of `audit_chain_verifier` in user-service.** Proposed: WS-14.18 (see 09.12).
- **`AUDIT_HMAC_RETIRED_KEYS_JSON`** needs a row in `deploy/env/env-contract.yaml`, both compose files and the rendered `.env.example`; without it the audit key cannot be rotated in a deployment. [integrator] WS-03.7 has it now. The rotation runbook (D-07) needs the audit key too.
- **Dead letters of analytics-service** hold a user's events, but analytics registers no erasure (it is no PHI service). D-24 says all outbox and dead-letter rows. [integrator] WS-18.13 has it now.
- **Events handled after an erasure** write the real user id again (new episode, new escalation, memory rows). Found by several scouts; ruling 1 of 06.11 makes one such case certain. [integrator] new small task WS-14.F3 (see `_order.md`, section 8); WS-14.14 creates its column.
- **About 260 log calls with `error=str(e)`** in `src` and `services`. 09.13 weakens the effect. Only therapy, diagnosis and analytics have a task; orchestrator, memory, personality, user and the shared packages have none.

# Area: identity


Checked against `fc83e0e` (2026-12-23) by reading code, briefs, plan and held patches. I ran no test and no container.
Read after the brief; where it corrects the brief it wins, and a ledgered Ruling wins over both. Every "Ruling" below is a proposal until the controller ledgers it.
No W2 identity task (08.1 to 08.7) has landed, so "exists after 08.x" means that task's brief plus its section in `W2-readiness.md`.

## Order and shared files

- **Lane order (one user-service lane):** 08.9, 08.10, 08.11, 08.12, 08.21, then 08.8 (after 14.16), 08.13 (after 14.17), 08.14 (last, after 09.11 and 04.10).
  The DAG has 08.8 first and 08.21 after 08.13. Both edges are only shared files. 08.8 waits for 14.16, which waits for 14.13, 06.11 and 09.11; the Google chain waits for none of these. 08.21 blocks 11.21 (crisis resources by locale), so it should not wait for the consent chain.
- **Real edges:** 08.9 -> 08.10 -> 08.11 -> 08.12. 14.16 -> 08.8. 14.17 -> 08.13. 09.11 + 04.10 + 08.8 + 08.12 -> 08.14. W2 edges are in each section.
- 05.12 (stub IdP) is **not** needed to build 08.9 to 08.12. It proves them on the stack with 05.16.
- **Shared with the WS-14 lane:** the user-service suite, `src/main.py`, `src/api.py`, `tests/test_ws14_f2_column_updates.py` and its `_pg` twin. Run WS-08 and WS-14 tasks one after the other, or rebase after each landing.
- Mutex keys missing in the DAG: `tests/solace_security/test_oauth_id_token_verify.py` (08.9), `src/infrastructure/oauth_google.py` (08.10), `src/api.py` (08.11, 08.13), the two f2 files and `test_mvp_107_runtime_adoption.py` (08.12), `docs/api/auth.md` (08.13).
- **AWS:** none of the eight needs it. **Owner setup, not a question:** a real Google sign-in needs an OAuth client in Google Cloud (id, secret, callback URI). Everything is built and tested without it, and sign-in stays off (404) until both values are set.

## Applies to all eight

- Commands: `export PYTHONPATH="$PWD:$PWD/src" ENVIRONMENT=test TELEMETRY_ENABLED=false`, then `.venv/bin/python -m pytest <path> -o "addopts=" -p no:logging -q`. Real infra also needs `SOLACE_REQUIRE_REALINFRA=1`. `tests/realinfra/identity-auth-mfa` runs in its own process.
- `UserRepository.update` does not exist (WS-14.F2), and a test forbids it. Test set-up uses `state.user_repository.overwrite(user)`; `get_by_id` returns a copy.
- Strict means `USER_SERVICE_ENV` OR `ENVIRONMENT` is staging or production: use `_is_strict(...)` in `identity_wiring.py` and 08.2's helper from `api_deps.py` in `oauth.py`. Never the bare `is_strict_environment()`.
- Every new attribute on `app.state.service` gets a default of None in `ServiceState` (`services/user-service/src/main.py`) and one in the test kit. A route whose store is missing answers 503 `IDENTITY_BACKEND_UNAVAILABLE`.
- Log `error_type` only, never `str(exc)`. This also closes the `oauth.py` part of handoffs.md:126.
- `test_mvp_107_identity_split.py` checks route subsets, so new routes keep it green. `docs/api/auth.md` must name every new path (08.7's doc test).
- After 08.10, a route that returns a token or a code sends `Cache-Control: no-store`.
- `solace_app` has DML on `oauth_accounts` (non-RLS by design). `consent_records` and `user_preferences` are under FORCE RLS: read them inside `acting_as_user(user_id)`.

## WS-08.8 (ready-with-addenda; after 14.16)

**Stale in the brief**
- The route is `api_auth.py:539-566`, not `api.py:984`. No existing test covers `DELETE /users/me`, so none changes.
- "The jti is blacklisted before `delete_user`, so a concurrent second DELETE cannot reuse it" is not true: reading the blacklist and then writing it are two steps. Claim the token atomically with 08.6's store: `rotation_store.consume(jti, expires_at=<token exp>, child_jti=str(uuid4()))`; any `kind` but `"rotate"` is 401 `REAUTH_REQUIRED`. Keep the blacklist check in `verify_reauth_token`.
- For that claim, `verify_reauth_token` must return the jti **and** the expiry. Return a small frozen dataclass and change the interface line.
- **An account created by Google has a random password that nobody knows** (`oauth.py:308`). As written, such a user can never delete their account: `code` comes in W4 (08.17), and so does password reset (08.18). No task owns this. See ruling 1.

**Files (add):** `services/user-service/src/main.py` (`step_up_guard = None`).

**Dependencies**
- W3: **14.16 really has to land** (`DeleteUserResult.erasure_request_id`; today it does not exist). The tests use spies, so everything can be built before; only the landing waits.
- W2, all hard: 08.2 (kit), 08.3 (`verify_password_async`), 08.4 (`SessionRevoker`, `sid`, `amr`, 503 mapping), 08.6 (rotation store), 08.7 (`docs/api/auth.md`), 04.9 (envelope).

**Rulings**
1. A fresh Google sign-in is re-authentication. `/auth/reauth` without password and code gives a token when the access token's `amr` contains `google` and the session record's `created_at` is at most 300 s old. An older Google session gets 401 `REAUTH_REQUIRED` ("sign in with Google again"); a password session without a password gets 400. Neither counts as a failure. `created_at` never moves (`update_activity` changes only `last_activity`), and refresh does not renew it. - The right to erasure must not wait for W4 - cost if wrong: an access token stolen within 5 minutes of a Google sign-in can delete that account.
2. Erasure succeeded but `revoke_all` failed: answer **202** with the id and log one ERROR `erased_account_sessions_not_revoked`. This replaces the 503 that 08.4's section gives for deletion; change its test here. - The id is the user's only receipt and the erasure cannot be repeated; refresh re-reads the account, so an old access token ends within its lifetime - cost if wrong: up to 15 minutes of a token on an erased account.
3. A failing claim, counter or session store is 503 **before** `delete_user` runs.
4. Re-read the account in `/auth/reauth`: gone, suspended or inactive is 401 `ACCOUNT_UNAVAILABLE`. A token without `sid` is 401 `INVALID_TOKEN`.
5. A failed reauth does not touch `login_attempts`.

**Traps**
- The reauth token carries only `sub`, `type`, `sid`, `purpose`, `jti`, `iat`, `nbf`, `exp`, `iss`, `aud`. `_generate_token` adds `email`, `role` and `roles`: do not use its payload.
- Add tests: a reauth token as bearer is 401 here, and the shared `JWTManager` refuses it (its `TokenType` has no `reauth`; do not add one).
- `EXPIRE ... NX` needs Redis 7: compose runs `redis:7-alpine`, and fakeredis 2.36 supports it. Send the EXPIRE on every INCR, so a crash between the two does not leave a counter without an end.
- CORS allows every request header, so `X-Reauth-Token` needs no change there. `/auth/reauth` already has its limit (10 a minute, per user).

**Hand-offs:** none by id. Leaves for 08.17: `code` in `/auth/reauth`. handoffs.md:285 (a retried deletion) belongs to 14.15/14.16.
**Proof:** the new file plus one fakeredis test of `RedisFailureCounter` (TTL set once), one with two parallel DELETEs (one 202, one 401, one erasure), the two Google cases; then the user-service suite.

## WS-08.9 (ready-with-addenda)

**Stale in the brief**
- **The verifier cases are not in `test_oauth_google.py`.** All seven are in `tests/solace_security/test_oauth_id_token_verify.py`, which loads `oauth_google.py` alone from its path. Deleting `verify_id_token` turns that file red in another suite. Rewrite the seven there with `verify_id_token_async` and a `JWKSCache` on `httpx.MockTransport`; keep the names and the expected exception types. `test_oauth_google.py` needs no edit.
- Because of that loader, `oauth_google.py` must stay **without relative imports**.
- `bool("false")` is True, so an `email_verified` of `"false"` would pass today. Accept only `True` or `"true"`.
- 08.10 must send a nonce, but its file list lacks `oauth_google.py`. Add `nonce: str | None = None` to `build_authorization_url` here.

**Files (add):** `tests/solace_security/test_oauth_id_token_verify.py`, `services/user-service/src/main.py` (`oauth_jwks_cache = None`). Drop `test_oauth_google.py`.

**Dependencies:** 08.3 (kit: `ticks_during`, `enable_google_oauth`). 08.4 and 08.6 only for `identity_wiring.py`. **Not 08.8, not 05.12.**

**Rulings**
1. An unverified Google email raises `EmailNotVerified(ValueError)`. 08.12 maps it to `email_not_verified`; with a plain `ValueError` that answer could never occur in production, only with the test's stub.
2. JWKS lifetime: `max-age` when present, limited to 60 s to 24 h, else `ttl_seconds`. An empty or expired cache always fetches; the 60 s interval limits only the refetch for an unknown kid. A failed fetch is not cached and an expired key is not used: the sign-in fails. - cost if wrong: Google sign-in stops while Google's key endpoint is down; password login goes on.
3. A blank endpoint variable means Google's default. In strict, an endpoint that is not https logs one WARNING `google_oauth_endpoint_not_https`; refusing it would stop the strict E2E stack, whose stub is plain http (05.12), and compose sets the real values as fixed text.
4. Wire the verifier as `functools.partial(verify_id_token_async, jwks=cache)`, so a caller passes only `(id_token, settings, expected_nonce=...)`.

**Traps**
- Build keys with `jwt.PyJWK(jwk, algorithm="RS256").key`, only from entries with `kty` RSA and `use` absent or `sig`. One bad entry must not lose the others.
- Give the whole fetch one time limit (`asyncio.timeout`): httpx limits each phase, not the sum.
- `google_oauth_token_exchange_failed` and `google_oauth_id_token_invalid` in `oauth.py` log `str(exc)`; change both. The issuer error must not repeat the token's issuer.
- Keep the constant `GOOGLE_AUTH_URL`: two test files import it.

**Hand-offs:** none.
**Proof:** new file (add: `email_verified: "false"` refused; failed fetch, then a working one succeeds at once; 5 parallel first uses fetch once), `tests/solace_security`, user-service suite.

## WS-08.10 (ready-with-addenda)

**Stale in the brief**
- `code: str` is a required query parameter. When the user presses Cancel, Google returns `?error=access_denied&state=...` and today's callback answers 422. Make `code` and `error` optional: a valid state and cookie with an `error` or without a `code` is a 302 to `?error=oauth_failed`.
- `/start` with an empty or missing `redirect_uri` must be 400 `REDIRECT_URI_NOT_ALLOWED`, not 422; the 404 of the disabled feature comes first.
- `_link_or_create_user` and `_mark_email_verified` raise `HTTPException`. In a callback they must become `error=account_unavailable` (403) or `error=oauth_failed`.
- `RedisOAuthStateStore.pop` is GET then DELETE, and a failed DELETE is only logged. Use GETDEL here too.
- Compose and the contract already have both variables and require them in strict once the client id is set (`docker-compose.prod.yml:185-186`). R-12 is left only with the staging text (WS-03.15).

**Files (add):** `services/user-service/src/infrastructure/oauth_google.py` (only if 08.9 did not add the nonce), `services/user-service/src/main.py` (`oauth_code_store`, `oauth_allowed_origins`), `docs/API-HANDOFF.md` §2.2 if 11.15 left the text that says the callback returns tokens (R-13).
In `test_oauth_endpoints.py`: `TestStart` reads `store._entries[state][0]` as a string and sends no `redirect_uri`; three success tests expect tokens from the callback; the suspended and locked tests expect 403.

**Dependencies:** 08.9; W2: 08.4 (`session_id`, `amr` in `generate_token_pair`), 08.2 (strict helper, kit), 04.9, 08.7 (doc). `enable_google_oauth` and `google_round_trip` come from 08.3.

**Rulings**
1. The code payload holds `flow: "login"`, and `/exchange` refuses any other flow with 400 `INVALID_CODE`. **08.12's link code uses the same store; without this check a link code posted to `/exchange` would give tokens for a password account without its password.**
2. `/exchange` re-reads the account and applies the same gate as login. Unavailable is 401 `ACCOUNT_UNAVAILABLE`. After `create_session` it does 08.4's second read (account gone or stopped: revoke the new session, 401).
3. Compare origins as `(scheme, host[:port])` in lower case, without a default port. Refuse any character up to U+0020, a backslash, an `@` in the authority, a fragment, a `*`, and every scheme but http and https. In strict, an http origin logs a WARNING (the strict E2E overlay uses one). - A custom app scheme can be claimed by another app on the phone, which would then receive the code - cost if wrong: the mobile app must use an https app link; tell its team through `docs/api/auth.md`.
4. Add the answer with `urlsplit`/`urlencode`: keep the caller's own query, and drop any `code`, `error` or `link_code` already in it.
5. State store down is 503 in JSON at `/start` and `/callback`. Code store down is a 302 to `error=oauth_failed`. In-memory stores in strict refuse the start (`_is_strict` + no Redis), as today.
6. `OAuthConfigError` subclasses `RuntimeError`; `start_identity` turns it into `StartupDependencyError("google_oauth", <names only>)`.

**Traps**
- Pop the state first, then compare the cookie with `hmac.compare_digest`: a mismatch must use the state up.
- The kit's base URL is https, so the `Secure` cookie comes back; with an http callback URI it must not be `Secure`, or the E2E harness never sends it.
- Two tabs overwrite each other's cookie; the first one ends in `OAUTH_STATE_MISMATCH`. Accept it and say so in the doc.
- `increment_stat("logins")` moves to `/exchange`.
- Test the two Redis stores on fakeredis (GETDEL works there): two parallel `take` calls give one payload, and no raw code is in any key.

**Hand-offs:** none by id. Leaves for 05.16: `?error=` values and the cookie rule.
**Proof:** new file, `test_oauth_endpoints.py`, `test_mvp_210_argon2_off_loop.py`, user-service suite, `tests/bootstrap -k user-service`.

## WS-08.11 (ready-with-addenda)

**Stale in the brief**
- Lines moved: `api_auth.py:~327` (login) and the old callback at `oauth.py:281`, which 08.10 moves to `/exchange`.
- `client_ip` with env-resolved hops is there (07.7 is done). Compose sets hops 0 in dev and 1 in strict.
- R-9 (consent records) has **no owner in WS-14**. It is one line, `api.py:350`. Take it here, or MVP-326 stays open.

**Files (add):** `services/user-service/src/api.py`, new `services/user-service/tests/test_mvp_326_consent_client_ip.py` (the test that R-9 describes). [integrator] This task is the only owner of R-9; 14.17 no longer has it.

**Dependencies:** 08.10 (`/exchange`); W2: 08.2 and 08.4 (`sid` in the token, needed by the test). R-9 itself needs nothing.

**Ruling:** `client_ip` returns the text `"unknown"` without a peer; store None in that case. - Consent evidence must not hold a word that looks like an address, and the column is `VARCHAR(45)` - cost if wrong: one line.
Put this in one helper in `api_deps.py`, for example `request_ip(request) -> str | None`, and use it in login, `/exchange`, `/link` (08.12) and consent. If the value is longer than 45 characters, store None too: `ConsentRecord` would otherwise refuse the consent.

**Trap:** `test_ws14_f2_column_updates.py` and its twin call `login()` with `client=None` and a plain dict as headers. `client_ip` reads headers only when hops > 0, so they stay green with hops 0; do not set `TRUSTED_PROXY_HOPS` for that suite.
**Hand-offs:** none.
**Proof:** both new files (add: two hops in the header, the right-most counts), user-service suite.

## WS-08.12 (ready-with-addenda)

**Stale in the brief**
- `oauth_accounts.id` has **no default** (slot 004): the INSERT must pass `uuid4()`.
- `tests/test_ws14_f2_column_updates.py:32` imports `_link_or_create_user`, and the `_pg` twin calls it (line 127). Deleting it breaks both files (the first at import, the second in its `google` cases). **Keep `_mark_email_verified`** and let the two `_google` callers read the row by email and then call it: the same write, the same answers.
- "strict without a pool raises" breaks `test_mvp_107_runtime_adoption.py::test_mvp_107_strict_event_bridge_failure_stops_startup` (its fake runtime has no pool). Pass a stand-in `pg_pool` there.
- `resolve_google_user` "unverified" never happens with the real verifier, which raises first: catch 08.9's `EmailNotVerified` in the callback and redirect to `email_not_verified`.
- A link code of 60 s is too short: a person has to type a password. See ruling 2.
- `create_user` sends a verification mail and waits for it. Google has already proved the address: pass 08.7's `send_verification_email=False`.

**Files (add):** `services/user-service/src/main.py` (`oauth_account_repository = None`), `services/user-service/tests/test_ws14_f2_column_updates.py`, `tests/realinfra/accounts-roster-consent-erasure/test_ws14_f2_column_updates_pg.py`, `services/user-service/tests/test_mvp_107_runtime_adoption.py`, `services/user-service/src/domain/erasure.py` (only the docstring that says "no live write path today", if 14.16 left it).

**Dependencies**
- 08.10 (code store, flow check), 08.11 (helper). W2: 08.3, 08.4 (it creates `tests/realinfra/identity-auth-mfa/conftest.py`), 08.7 (the mail parameter), 14.10 before any stack run.
- **14.16 is the consumer, not a dependency.** Until it lands, a deleted user's link row stays; both must be in before the W3 barrier. Set the repository always, also with Google off, or old rows are never erased.

**Rulings**
1. **`/link` accepts only `flow: "link"`, `/exchange` only `flow: "login"`**, both else 400 `INVALID_CODE`. Test both directions.
2. `OAUTH_LINK_CODE_TTL_SECONDS = 300`. The login code keeps 60 s. - cost if wrong: a stolen link code lives 4 minutes longer and still needs the password.
3. New account: `create_user`, then `link`, then `_mark_email_verified`. If `link` fails, delete the new row (`user_repository.delete`), log one ERROR and redirect to `oauth_failed`. Otherwise the address belongs to an account whose password nobody knows, and every later sign-in ends in `account_link_required`. If only the last step fails, repair it at the next sign-in: a linked subject whose Google email is verified and equals the account's email is marked verified.
4. `EMAIL_EXISTS` from `create_user` (two callbacks at once): read the subject again; linked now is that user, else `link_required`. Never return the account found by email.
5. A linked subject whose account is gone, suspended or locked is `account_unavailable`. Never create a second account for it.
6. `/link` order: account state (dummy verify when blocked), password, `record_login_attempt(True)` (False is 401), `link`, activate a pending account, session. `OAuthSubjectAlreadyLinked` is 409 `OAUTH_SUBJECT_LINKED` and creates no session.

**Traps**
- The ownership check after `ON CONFLICT DO NOTHING` is a second SELECT in the same connection; compare `user_id`, not the row count.
- `insert_minimal_user`: `email` must be unique also in lower case (slot 012, 14.11), and `role` holds 20 characters. The brief's values fit. Skip generated and nullable columns.
- The callback must write nothing when the email matches: assert the whole row, not three fields.
- Log neither subject nor email.
- Known gap, already in the plan: someone who registers a stranger's address first blocks that person's Google sign-in until password reset (08.18, W4). Record it in the exit note.

**Hand-offs:** R-14-10 (14.16 reads `state.oauth_account_repository`).
**Proof:** both new files, `test_oauth_endpoints.py`, user-service suite, real infra `identity-auth-mfa` and `accounts-roster-consent-erasure` (two processes), `tests/bootstrap -k user-service`.

## WS-08.13 (ready-with-addenda; after 14.17)

**Stale in the brief. The first point would block chat for everybody.**
- [integrator] 14.17 sets the user context inside `get_consent_status` (its section, first point). Check that; do not set it a second time here. The Postgres test below stays, because it is the proof for login.
- **The consent read must run inside `acting_as_user(user_id)`.** `consent_records` is under FORCE RLS keyed on `app.current_user_id`. Login, refresh, `/exchange` and `/link` have no authenticated user, so on real Postgres the read returns no rows and every token says `ok: false`. The unit tests use spies and stay green. 14.17's brief does not set the context; its section does. `_has_crisis_contact_consent` (`service.py:1343`) is the pattern.
- So "Real infra: no" is wrong. Add a Postgres test.
- `docs/api/auth.md` is not in the file list: add the `cns` claim.
- 14.17's consent route calls `revoke_all_user_sessions` directly. From this task on it can raise `IdentityBackendUnavailable`. [integrator] 14.17 already answers 503 `SESSION_REVOCATION_FAILED` for any failure there; only add a test that this exception takes that path.

**Files (add):** `docs/api/auth.md`, new `tests/realinfra/accounts-roster-consent-erasure/test_mvp_100_cns_claim_pg.py`; fakes that need `attach_revocation_blacklist` when they are given to a `SessionRevoker`: `_Sessions` in `test_ws14_f2_column_updates.py`, the `seen` object of the twin, and 08.4's own test doubles.

**Dependencies**
- W3: **14.17 has to land** (`get_consent_claim`); 08.12 (`/link`). The session half (`attach_revocation_blacklist`) can be built at once after 08.4.
- W2: 08.4, 08.5, 08.6 (refresh and grace re-mint). 14.11 and 14.12: without them, reading consent records on Postgres fails (`version` is an integer there).

**Rulings**
1. Limit the read to 1 s (`CONSENT_READ_TIMEOUT_SECONDS`), then `{"ok": False, "version": "unknown"}`. - Login must not hang on it - cost if wrong: chat is refused until the next refresh. Document: a client that sees `version: "unknown"` refreshes once.
2. One mint helper in `auth.py` for the four call sites (login, refresh with grace, `/exchange`, `/link`), which computes `cns` and `loc` from the user it is given. If 08.21 landed first, it already created that helper; extend it. - A fifth site (W4: MFA) then cannot forget a claim.
3. Tokens without `cns` (the unused `JWTService.refresh_access_token` and `AuthenticationService`) stay without it: 11.20 refuses them in strict.
4. [integrator] The consent route keeps 14.17's answer for a failed revocation: 503 `SESSION_REVOCATION_FAILED`, with the text that the consent change was saved. One code for one failure.

**Traps**
- `SessionRevoker.revoke_session` must still write the sid key when the session record is already gone, so it cannot only delegate: `SessionManager.revoke_session` returns early for an unknown id.
- Write all sid keys first, delete the records after (08.4's rule), so that a failed revocation can be repeated. `revoke_all_user_sessions` still returns the number of sessions.
- 08.4's tests replace `state.session_revoker._blacklist` with a failing one. For `revoke_all` the attached blacklist of the manager counts now: replace both.
- `RedisSessionManager` uses 08.4's sorted set by then, not the JSON list in the brief's line references.
- The TTL uses the configured access-token lifetime, not 15 minutes.
- Log no consent content: `user_id` and `error_type` only.

**Hand-offs:** R-14-9 (from 14.17), the `cns` and session halves. Consumers: 11.20, 05.16.
**Proof:** new file; new `_pg` file (four required consents granted: `consent_claim_for` called **without** a context gives `ok: true`; one revoked: false; another user's rows never count); user-service suite; real infra `identity-auth-mfa` and `accounts-roster-consent-erasure`.
**Model:** Opus, not Sonnet: it changes the revocation path and the consent gate's only input.

## WS-08.14 (ready-with-addenda; last)

**Stale in the brief**
- **14.18 also writes `ACCOUNT_DELETED`**, from `UserService.delete_user`; this task writes it from the route. Both tests demand their own row, so one deletion gives two rows. See ruling 1.
- `src.auth` gets `get_phi_codec` from `solace_security.phi_codec` (held in `pending/WS-09.7.patch`). Call it without arguments: `fake_codec` takes none, and 04.8 has made it strict by then.
- `revoke_token` has no `current_user`: take the user and the sid from the token that was just verified and revoked.
- The Postgres test sets `AUDIT_HMAC_KEY` in the process and calls `reset_audit_runtime()` only at its end. Make it a fixture with `finally`, and change into `tmp_path` first: `AuditSettings` reads `.env` from the working directory.

**Files:** as in the brief. Also the hand-built states that call `login()` directly, if they go red: `audit()` never raises without configuration, so none should.

**Dependencies, all hard**
- W3: 09.9 (event types), 09.10 (table), 09.11 (`audit_runtime`), 04.10 (configures it at boot), 08.8, 08.12, 08.13 (final shape of the call sites).
- W2: 09.7 and 04.8 (codec), 08.6 (`REFRESH_REUSED`).

**Rulings**
1. Keep both deletion rows and tell them apart: the route uses `action="DELETE /api/v1/users/me"` with the user as actor, 14.18 uses `action="delete_user"`. Both carry `erasure_request_id`; a report counts distinct ids. - No test changes, and a deletion by another caller is still recorded - cost if wrong: one row too many per deletion. Tell 14.18's builder.
2. Two more events, both existing types: the fifth wrong reauth also writes `AUTH_TOKEN_REVOKED` with `stepup_failures`, and an unavailable account at `/exchange` or `/link` writes `AUTH_LOGIN_FAILED` with `account_unavailable`. A session that ends without a row could not be explained later.
3. A failed audit write never changes the answer (09.11: 4 tries, then CRITICAL and a counter). - Login must not depend on it - cost if wrong: a missing row, with an alert.
4. Unknown and known accounts write the same number of rows per failure, and before the answer. A background task would lose rows on shutdown and would need its own context.

**Traps**
- `details` text must match `^[A-Za-z0-9_.:/{}=,\-]{0,128}$`; join `amr` with a comma and no space. Only the allowed keys: `sid`, `amr`, `mfa`, `reason_code`, `erasure_request_id`.
- Hash `email.strip().lower()`, the same rule as 14.10. Keep the purpose `auth_login_email`: it must not match `users.email_hash`.
- `resource_id` holds 128 characters, `action` too. The hash form is 74.
- A verification failure in dev (login allowed) writes only the success row.
- Call `audit_runtime.audit` through the module, never `from ... import audit`, or the spy sees nothing.

**Hand-offs:** none by id.
**Proof:** both new files, user-service suite, real infra `identity-auth-mfa`, `tests/bootstrap -k user-service`, one dev boot smoke with a login and `verify_chain()`.

## WS-08.21 (ready-with-addenda)

**Stale in the brief**
- `await state.user_repository.update(stored)` does not exist: use `overwrite(stored)`.
- "Depends on WS-08.13" is only the shared call sites. Run it after 08.12 and before 08.13 if 14.17 is late; then this task creates the mint helper of 08.13's ruling 2.
- `und` cannot come from a stored row today: `_row_to_entity` builds `User(...)`, whose validator refuses a bad locale, so the row does not load and login answers 500. The branch is a second line of defence; test it with `_Profile`, as the brief does.
- `User.locale` is never None or blank (NOT NULL column plus validator). Keep the branch.

**Files:** as in the brief.
**Dependencies:** 08.7 (`normalize_locale` with `re.ASCII` and `fullmatch`, Ruling of 2026-12-01) and 08.12. 12.2 is done. 07.12 and 11.21 read the claim; they are not needed here.

**Rulings**
1. A stored `en` without a country is issued as `en`, and the resolver then serves the generic fallback, not the US list. - D-29: never guess a country - cost if wrong: a US user whose app sends `en` sees no US numbers. So write in `docs/api/auth.md` that clients must send a region (`en-US`), and repeat it to 14.22 and the mobile team. The crisis pager is not affected.
2. A failure inside `locale_claim_for` never stops a login: `und` and one WARNING without the value.

**Traps**
- The claim is only in the access token; assert its absence in refresh and reauth tokens.
- `solace_clinical` is imported in the test only, never in `services/user-service/src`.
- 08.7's parity test and this one overlap. Keep both; the locales in the two tables must agree.
- Shared `TokenPayload` has no `loc` field until 07.12. Check with one test that today's shared validator accepts a token that carries the claim.

**Hand-offs:** Ruling WS-12.2 (progress.md:412, 469): the parity test must pass for the four letters and the newline case too; add them to its table.
**Proof:** new file, user-service suite, `tests/clinical` (unchanged, as a check).

## Work no task owns

- **Google-only accounts could not be erased before W4.** Proposed in 08.8, ruling 1.
- **Client IP on consent records (R-9).** Taken in 08.11, only there.
- A person whose address was registered first by someone else cannot use Google sign-in until 08.18 (W4). Exit note.
- 14.18 and 08.14 both record a deletion (08.14, ruling 1). [integrator] The section of 14.18 now says the same.
- A bad locale or email in one stored row makes that account's login answer 500 (`_row_to_entity`). Only SQL written by hand can cause it; proposed owner 14.22.
- `docs/STAGING-BRINGUP.md:78` still says that the OAuth endpoints do not exist: WS-03.15.
- `GET /auth/oauth/google/start` for the mobile app: only https app links are allowed (08.10, ruling 3). The app team must know before it connects.
- W4 stores for MFA and reset tokens in the erasure (R-10) have no WS-14 task yet.

# Area: accounts-consent-erasure


Checked read-only against `fd6aed9` (2026-12-23); no test was run. Read each section after its brief: where it corrects the brief it wins, and a ledgered Ruling wins over both. Every "Ruling" below is a proposal until the controller ledgers it. Facts that W1 or W2 will change name their task.

## Order and shared files

- **Can start before the rest of the user lane:** 14.13 (after 06.11, 09.11), 14.14 (after 14.11).
- **User lane, serial (one suite, shared files):** 14.15, 14.19, 14.22, 14.16, [08.8], 14.17, 14.18, 14.20, then 08.9 to 08.14 and 08.21. 14.19 and 14.22 wait for nothing in W3, so they fill a gap while 14.16 waits for 06.11 or 05.14.
- `domain/service.py`: 14.15, 14.16, 14.17, 14.18, 14.19, 14.22. `api.py`: 14.16, 14.17, 14.18, 14.19, 14.20, 14.22. `tests/fixtures.py`: 14.16. `src/main.py`: 14.16, 14.17.
- `tests/migrations/test_chain_real_pg.py` (`RLS_DEFERRED`): 14.14 here, 17.3 in W2. Land 17.3 first.
- `docker-compose.yml`, `deploy/env/env-contract.yaml`: 14.17, 14.19. No W3 task of WS-03 (03.7, 03.8, 03.20) does the "W3 env sync" of R-14-5, so these two take their own lines.
- **08.8 straight after 14.16.** Until 08.8 lands, `DELETE /users/me` starts an irreversible fan-out on a bare access token.
- None of the held patches in `pending/` touches a file named here. The running WS-04.8 worktree edits compose, the env contract and `.env.example`.

## Rules for every task here

- Commands in the briefs are PowerShell and stale. Use:
  ```bash
  export PYTHONPATH="$PWD:$PWD/src" ENVIRONMENT=test TELEMETRY_ENABLED=false   # real infra: add SOLACE_REQUIRE_REALINFRA=1
  .venv/bin/python -m pytest <path> -o "addopts=" -p no:logging -q
  ```
  Checkpoint: `.venv/bin/python docs/mvp/exec-state/tools/mvp_exec.py checkpoint "<task>:head"`. `asyncio_mode = auto` is set, so tests without a marker run.
- **`UserRepository.update(user)` does not exist** (WS-14.F2) and `test_ws14_f2_only_the_two_inserts_take_a_user_entity` forbids bringing it back. The erasure step is `anonymize(user_id) -> bool`. `get_by_id` returns a copy. Test set-up uses `InMemoryUserRepository.overwrite(user)`.
- `_updates_users` in the same file allows an `UPDATE ... users` statement only in `postgres_repository.py`.
- After WS-14.10 (W2) every users write calls the codec: the test keys come from `services/user-service/tests/conftest.py` and the real-infra `conftest.py` of that task. Do not assert a raw `email` column.
- Strict means `USER_SERVICE_ENV` or bare `ENVIRONMENT`: `identity_wiring._is_strict(SPEC.environment)` in `main.py`.
- After WS-04.9 (W2) only the real app renders `{"error": {...}}`. Tests on a bare `FastAPI()` still see `{"detail": {"code": ...}}`, as the briefs assert.
- `tests/realinfra/accounts-roster-consent-erasure` runs in its own process.

## WS-14.13 (ready-with-addenda)

**Stale or wrong in the brief**
- `solace_security/audit_runtime.py` (09.11), `AuditEventType.ACCOUNT_ERASED_IN_SERVICE` (09.9), `erase_user_events` and `UserErasureCompletedKafkaEvent` (06.11) do not exist today. The rest does: `ServiceEventPlane.subscribe/publish`, the three error classes, `acting_as_user`, `UserDataErasure`.
- "The `RuntimeError` for zero stores becomes `NonRetryableEventError`": check `if not erasure.store_names` first instead of catching `RuntimeError`.
- `erasure.py` stores and logs `str(exc)` of each store (lines 161, 162, 196). It is the only path on which this handler can leak a store's text. Fix it here (open hand-off).

**Files to declare**
- `src/solace_infrastructure/gdpr/consumer.py` (new), `tests/solace_infrastructure/test_mvp_029_erasure_consumer.py` (new).
- `src/solace_infrastructure/gdpr/erasure.py`: `report.failed[name] = type(exc).__name__`; both log lines use `error_type=`.
- `tests/solace_infrastructure/test_gdpr_erasure.py` (pinned): line 82 asserts `"boom" in report.failed[...]`. Change it to `== "RuntimeError"` and assert that "boom" is nowhere in the report or the logs. The erasure tests of the services only check which store is in `failed`.

**Real dependencies:** 06.11, 09.9, 09.11 (all W3; 09.11 needs 09.10). No W2 task. 06.8 and 07.1 are done. Consumers waiting for it: 11.18, 12.12, 13.14, 15.13, 16.13, 17.11, 18.12 (12.12 and 13.14 do not list it in their "Depends on"). **14.16 does not use it.** It is the first bottleneck of W3 erasure, so give it a slot as soon as 09.11 lands.

**Must do**
- Raise with `from None`; name the stores from `ErasureIncomplete.failed`, `event_tables` for a failing `erase_user_events`, `caches` for a failing purge. The text goes to the dead-letter row.
- Match on `event.event_type != "user.deleted"`, not only on `isinstance`.
- Import `audit_runtime` as a module and call `audit_runtime.audit(...)`; the tests patch it there. `erase_user_events` is patched on `consumer` itself. Do not add either to `gdpr/__init__.py` (import cycle: the user, memory and therapy domains import that package).
- Add tests: a purge that fails is retryable and publishes nothing; a failing `erase_user_events` too; a redelivery with zero rows still reports completion; the audit `stores` value passes `sanitize_details` (at most 128 characters of `[A-Za-z0-9_.:/{}=,-]`, else it is stored as `[REDACTED]`).

- [integrator] Add `watch_late_consumer(runtime, group_id)` to `gdpr/consumer.py`. The runtime registers the plane's tasks before a service subscribes, so a group added later is missing from `/live` (it is in `/ready`). The helper takes `runtime.event_plane.long_running_tasks()[f"consumer:{group_id}"]`, calls `runtime.register_background_task`, then `runtime.register_shutdown("event_plane_drain", plane.stop)`, as `notification-service/src/main.py::_start_crisis_consumer` does. It does nothing without a plane or a task. The seven services and the tracker of 14.16 call it after their subscription.

**Rulings**
- A retry reports the counts of its own run (0 for what the first run already deleted). The counts are evidence, not a sum - cost if wrong: one lower number in the status view.
- Each erased attempt writes its own audit row; a failed completion publish repeats it - cost if wrong: more rows, never a missing one.

**Hand-offs:** closes `(from WS-14.5) ... gdpr/erasure.py logs str(exc)`. Write one for **WS-06.11**: `erase_user_events` must not delete an unsent outbox row or an unresolved dead letter of `safety.crisis.detected` or `safety.escalation.triggered`. In notification-service that dead letter is a page no clinician got yet, and the reaper still retries it. Proposed there: skip those types while the row is unsent or unresolved, and let retention remove them.

**Traps:** the consumer cuts an attempt after 30 s (`handler_timeout_seconds`) and starts the handler from the beginning, so every deleter must be safe to repeat. A non-retryable event is never tried again: a service that registers no store loses its erasure for good.

**Proof:** the new file, `tests/solace_infrastructure`, `tests/solace_events`, and the seven services' `test_gdpr_erasure*.py` (each in its own process) because of the `erasure.py` change.

## WS-14.14 (ready-with-addenda)

**Stale or wrong in the brief**
- "Neither table has RLS" is right, but `erasure_requests` has a `user_id` column, so `test_mvp_041_user_scoped_data_is_rls_protected_at_head` turns red. Add `"erasure_requests"` to `RLS_DEFERRED` with its reason: written after the user is gone and read by an admin; ids, service names and counts only. `erasure_service_completions` has no `user_id` and must not be in the set.
- The raw connection rejects a dict for JSONB. Call `await init_connection(conn)` (`solace_infrastructure.database.connection_manager`), as `superuser_conn` does, instead of `json.dumps`.
- Keep the W1 body and the W2 body of WS-14.11 (`email_hash`, `uq_users_email_plaintext`, the consent columns). Keep the `if not _is_postgres(): return` guard.

**Files to declare:** `migrations/versions/012_user_accounts.py`; the new test; `tests/migrations/test_chain_real_pg.py` (`RLS_DEFERRED` only).

**Real dependencies:** WS-14.11 (W2), because it edits the same function bodies. Nothing else: 02.3 is done, and "runs first in the W3 schema lane" is lane order only.

**Rulings**
- `REVOKE DELETE ON erasure_requests, erasure_service_completions FROM solace_app` in `upgrade()`. D-24 keeps these rows like audit rows, and 009 grants DELETE by default. No code of 14.16 deletes them - cost if wrong: one GRANT. Test with `has_table_privilege('solace_app', ..., 'DELETE')` is false.
- Add a CHECK that `completed_at` is set exactly when `status = 'complete'` - cost if wrong: one constraint.
- [integrator] Add `repeat_count SMALLINT NOT NULL DEFAULT 0` to `erasure_requests`, for the repeated erasure (WS-14.F3). Slots are easier to fill once than to amend later, because every database at head must be recreated - cost if wrong: one unused column.
- Name every index and constraint (`ix_erasure_requests_user_id`, `uq_erasure_requests_open_user`, `ck_erasure_requests_status`).

**Hand-offs:** the "(from WS-14.4) every later slot owner" downgrade check covers it; no extra test needed.

**Traps:** drop `erasure_service_completions` before `erasure_requests` in `downgrade()`, and undo the W3 part first. `SCHEMA_HEAD` does not change, so every database already at head must be recreated (`docker compose down -v`). Say so in the report.

**Proof:** `tests/migrations`, then `tests/realinfra/accounts-roster-consent-erasure`.

## WS-14.15 (ready-with-addenda)

**Stale or wrong in the brief**
- `user.soft_delete()` plus `update(user)` is gone. The final step is `await self._user_repo.anonymize(user_id)`; False means the row vanished: `USER_NOT_FOUND`.
- `AccountTokenRepository.delete_for_user` exists in all three classes. `UserService` already holds it as `self._account_tokens`: pass that to `build_user_data_erasure`.
- `UserService.delete_user` still has `self._event_publisher.publish_user_deleted(...)`. No class implements it and `main.py` injects no publisher. Leave it for 14.16 to remove.
- The erase must run inside `acting_as_user(user_id)`: the W1 code relies on the request's context. The final `anonymize` needs no context (`users` has no RLS).

**Files to declare:** the brief's, plus these pinned tests, which read `report.deleted["user_profile"]` or expect `erase()` to anonymise:
- `services/user-service/tests/test_ws14_f2_column_updates.py`: the two erasure tests (about lines 287 to 315). Call `env.users.anonymize(uid)` or `delete_user` instead.
- `tests/realinfra/accounts-roster-consent-erasure/test_ws14_f2_column_updates_pg.py`: `_erasure` (line 149). Return `str(int(await env.users.anonymize(env.uid)))`. All its assertions then keep their meaning. WS-14.10 (W2) edits the same file first.
- `tests/test_gdpr_erasure.py`: also `test_erase_missing_user_reports_zero_not_failure`, and the "anonymises" half of the first test moves to `test_delete_user_routes_through_erasure`.

**Real dependencies:** 14.6 is done. **14.10 (W2) lands first**: it rewrites `anonymize()` (ciphertext and a new `email_hash`) and both f2 files. The logic here does not need the codec, so a built patch only needs a rebase.

**Rulings**
- A failed erase leaves the account live, although preferences or the care team may already be gone. Do not restore them: the retry finishes the job, and a crisis page falls back to the on-call roster meanwhile - cost if wrong: a user who changes their mind needs a new assignment.
- Any store error is `DELETE_FAILED` with the fixed text; the log gets store names and `error_type` only.

**Hand-offs it closes:** `(from WS-14.F2) delete_user answers USER_NOT_FOUND once the users row is erased`; `(from WS-14.4) ... must delete account_tokens rows explicitly` (accounts half; safety is 12.12); `(from WS-14.6) register account_tokens with delete_for_user`.

**Traps:** `_get_user_data_erasure` caches the registry. Rewrite the module docstring of `erasure.py`: it says that `user_profile` is a store. Keep `consent_records` out (D-24). `test_mvp_106_transactional_signup.py` pins the text "Account deletion failed".

**Proof:** both new files, user-service suite, real-infra directory.

## WS-14.16 (ready-with-addenda)

**Stale or wrong in the brief**
- `PostgresUserRepository.update(user, *, conn=None)`: does not exist. Give `anonymize(user_id, *, conn: asyncpg.Connection | None = None) -> bool` the connection instead, in the ABC and the in-memory class too. With `conn` it joins the caller's transaction; `_change` keeps handling the case without one.
- `finalize(user: User, ...)` takes an entity, which WS-14.F2 forbids. Use `finalize(user_id: UUID, *, request_id, reason, local_stores, expected_services, publish, user_repository: UserRepository) -> bool`. `user_repository` is the existing pattern of `complete_account_setup`: Postgres calls its `anonymize(conn=conn)`, and the in-memory class anonymises only after `publish` succeeded. False means no such user, and nothing is written. The brief's tests build `InMemoryErasureRequestRepository()` without arguments and stay as they are.
- **The strict check breaks a pinned test in the place where the brief puts it.** `test_mvp_107_strict_event_bridge_failure_stops_startup` runs a strict lifespan on `fake_runtime(event_plane=None)` and expects `ConnectionError` from the bridge. Put both the `StartupDependencyError("event_plane", ...)` (two arguments) and the `subscribe` call in `lifespan`, **after** the bridge block, not in `build_user_service_state`.
- `runtime.event_plane` is already started for this service (04.6, done) and the bridge reuses it. `subscribe` after start is allowed.
- `DELETE /users/me` passes the sentence "User requested account deletion" until 08.8. The service must not store or publish free text: map anything outside `{"user_request", "admin_request"}` to `user_request`. `test_gdpr_erasure.py` passes free text too.
- `delete_user` in strict needs to know strictness: add `strict: bool = False` to `UserService.__init__`, and `main.py` passes `_is_strict(SPEC.environment)`.
- `user.created`: no publisher is injected today, so nothing leaks today. The `to_kafka_event` change is still right. `test_events.py` tests only the domain event and stays green.

**Files to declare:** the brief's, plus `services/user-service/tests/test_mvp_107_runtime_adoption.py` (new cases: strict without a plane refuses; the tracker subscribes with its group) and `tests/contracts/expected_failures.yaml` (remove the seven `user__*` producer entries that 05.14 adds, or they fail as strict XPASS). `test_gdpr_erasure.py` and `test_service.py` go through `delete_user` without a plane: they stay green on the dev path.

**Real dependencies**
- 14.14, 14.15, **06.11** (event class and `erase_user_events`), all hard.
- **05.14**, only for `test_mvp_357_user_event_contracts.py`; it needs 05.10 (W2). [integrator] Do not wait for it: 14.16 is on the longest chain. Add that file when 05.14 is in.
- 14.13: not needed; lane order in the plan only. 06.8 is done. 14.10 (W2) through 14.15.

**Rulings**
- `(from WS-14.5) publish user.created through the outbox inside the signup transaction`: do not build it here. No service consumes `user.created`, the brief's file list does not include it, and it would send a user id to Kafka for nobody. Tick the hand-off with this reason - cost if wrong: one `publish` call in `save_with_preferences`.
- Remove `publish_user_deleted` from `delete_user`, so that there is one publisher only.
- `record_completion` ignores a service outside the expected set and stores nothing for it. A second completion of a service keeps the first row.
- analytics-service stays out of the seven (D-18: it holds no PHI; no ClickHouse in the pilot). Turning ClickHouse on needs its consumer, its contract and an eighth name - cost if wrong: its user-tagged rows outlive the account.

**Must do**
- Order: live-user lookup; local erase as the user (`event_tables` included); then `finalize`: anonymise, insert the request, publish, all on one `ConnectionPoolManager.transaction()`. Local events are erased before `user.deleted` is written.
- `finalize` raises on any failure (also `EventPublishError`), so the transaction rolls back; `delete_user` answers `DELETE_FAILED`. Log `error_type` only: asyncpg's text can quote the row.
- [integrator] After `subscribe`, call 14.13's `watch_late_consumer(runtime, ERASURE_TRACKER_GROUP)` when 14.13 is in, else leave it to 14.13's landing.
- `record_completion`: `SELECT ... FOR UPDATE`, insert `ON CONFLICT DO NOTHING`, count, close. Add a real-Postgres test with seven parallel completions that ends `complete` once.
- Unknown request in the tracker is `NonRetryableEventError`. A database error must propagate, so that the consumer retries.
- `GET /admin/erasure-requests/{request_id}`: declare the parameter as `UUID`, `require_roles("admin")`, and test 401, 403 and 404.
- `oauth_accounts` is registered only when `state.oauth_account_repository` exists (08.12, later in W3). Test the registration with a fake.

**Hand-offs:** closes `(from WS-14.5) WS-14.16` as above. Leaves for 08.8 the mapping 202, 404, 503; for 14.21 (W4) MFA on the admin route.

**Traps:** a plane in memory (dev without Postgres, or `EVENTS_ENABLED=false`) ignores `conn`, warns once and sends nothing: the request then stays `fanout`. If the reply to the COMMIT is lost, the retry answers 404 although the erasure runs. A partly landed W3 leaves every request in `fanout` until all seven consumers exist; that is expected until WS-05.15.

**Proof:** the three new files, user-service suite, `tests/contracts`, real-infra directory, `tests/bootstrap -k user-service`, one dev boot smoke. The full fan-out is WS-05.15.

## WS-14.17 (ready-with-addenda)

**Stale or wrong in the brief**
- **`get_consent_status` must read inside `acting_as_user(user_id)`.** `consent_records` is under FORCE RLS, and 08.13 calls `get_consent_claim` at login and refresh, where no user context exists. Without it Postgres returns no rows, every token says `ok: false` and nobody can chat. In-memory tests cannot see it, so "Real infra: no" is wrong.
- Reading consent records from Postgres fails until WS-14.12 (W2) lands (`version` is an integer column today). That dependency is real.
- `ConsentService` has no caller in production. `EventPublisher` and `ConsentRepository` in the same module go with it. `event_bridge.py` no longer logs `str(e)`; `domain/consent.py` does and disappears here.
- [integrator] Request R-9 of WS-08 (client IP on consent records) belongs to WS-08.11, which adds the helper that login and Google sign-in use too. Do not take it here.
- Session revocation: `session_manager.revoke_all_user_sessions` only deletes session records today; the access token lives on for up to 15 minutes. After 08.4 (W2) `SessionRevoker` exists, and 08.13 (W3) makes the session manager call revoke the sids too. Keep the brief's call through `get_session_manager`; the test overrides exactly that.

**Files to declare:** the brief's, plus
- `services/user-service/src/main.py` (pass `consent_policy=ConsentPolicySettings()`; an invalid version refuses the start),
- `services/user-service/README.md` (lines 18, 36, 180: `ConsentService`, the list of required consents),
- `docker-compose.yml` and `deploy/env/env-contract.yaml`: a literal `USER_SERVICE_CONSENT_DOCUMENT_VERSION: "1.0"` for user-service, not secret, not required, without `source` (so `.env.example` does not change),
- `tests/realinfra/accounts-roster-consent-erasure/test_mvp_100_consent_status_pg.py` (new),
- `services/user-service/tests/test_consent.py` (delete, 15 tests).

**Real dependencies:** 14.12 (W2; stored document version), 14.16 (`event_plane` keyword). 08.4 (W2) is only a better revocation. 08.13 and then 11.20 wait for this task.

**Must do**
- Real-Postgres test: with no request context, a user with all four consents gets `{"ok": True, "version": "1.0"}`; another user's records never count; a revocation turns it to False.
- Move the still valid cases of `test_consent.py` into the new file before you delete it: the latest record wins, a tie counts as revoked, an expired record is not consent, another version is not consent, an older grant does not count after a revocation.
- `document_version` gets the pattern of `ConsentRecord.version` (`X.Y` or `X.Y.Z`, `fullmatch`) and at most 20 characters.
- `CONSENT_VERSION_MISMATCH` answers 400 through `_error_detail` with its own fixed message. A revocation is accepted at any version.
- Publish `user.consent_changed` with `source_service="user-service"` in its metadata; the outbox refuses a foreign owner. The brief's fake plane does not check this.

**Rulings**
- If the record is saved but the sessions cannot be revoked, answer 503 `SESSION_REVOCATION_FAILED`; the message says that the consent change is stored. Log ERROR with ids only. A second identical request stores another record and revokes again. A 201 would claim that chat is blocked - cost if wrong: one extra click.
- Refuse a stale grant only for required types; `crisis_contact` and the other optional types take any valid version.
- D-23 is built with `data_processing` as a fourth required consent, as the brief says - cost if wrong: legal (X-06) removes one tuple member.

**Hand-offs:** closes the `domain/consent.py` half of `(from WS-14.5) ... still put str(e)`. Leaves for 05.16 and the client: after a grant the user must refresh to get `cns.ok=true`.

**Traps:** login must work without consent, or a user could never consent again. Do not gate any crisis answer here; that is 11.20's rule.

**Proof:** the new unit file, user-service suite, the new real-infra file, `tests/deploy/test_env_contract.py`.

## WS-14.18 (ready-with-addenda)

**Stale or wrong in the brief**
- **`audit_phi_access` depends on the shared `solace_security.middleware.get_current_user`**, while the three GET routes use the local one from `api_deps`. Both then run. In production both accept the same token. In tests, a client without a patched shared manager now gets 401: `test_api.py` (`GET /users/me` at 352, 632, 638; preferences at 500; consent at 579) and `test_oauth_endpoints.py:234`. Patch them as `test_api.py:398` does (`_get_jwt_manager` returning a `JWTManager` with the test secret). The W2 kit `identity_testkit.py` (08.2) needs the same if a test of the 08 series reads these routes.
- "The admin on-call route" is two routes: `PUT /admin/clinicians/{id}/on-call` and the older `PUT /users/{id}/on-call`. Audit both.
- The internal router checks its permission at router level, so `get_care_team` has no principal. Add `service: AuthenticatedService = Depends(get_current_service)`; FastAPI caches it, and `service.service_name` is the actor.
- `configure_service_audit` raises `AuditConfigError` when `AUDIT_HMAC_KEY` is empty, and compose leaves it empty in dev. As written the CLI could create no clinician on a dev stack.
- **Two tasks audit the same deletion.** WS-08.14 also writes `ACCOUNT_DELETED`, in the route. See the ruling below.
- [integrator] **Nobody starts `audit_chain_verifier` (09.12).** CR-8 wants it in user-service only, and the 04.10 brief does not have it. Start it here in `src/main.py`: `register_background_task`, then `register_shutdown`; not without an audit configuration.

**Files to declare:** the brief's, plus `services/user-service/src/main.py` (the verifier), `services/user-service/tests/test_api.py`, `tests/test_oauth_endpoints.py`, `tests/test_mvp_103_roster_api.py` (new care-team audit case), `tests/test_mvp_105_provision_cli.py` (audit cases; it must still print exactly two lines), `tests/identity_testkit.py` if it needs the patch.

**Real dependencies:** 09.9, 09.11, 09.12, 04.10 (hard: configuration in the service); 14.16 and 14.17 (hard: `erasure_request_id`, consent codes). 14.8 and 14.9 are done.

**Rulings**
- **The care-team audit never delays a crisis page.** The pager gives up after 3 s, while `audit()` waits for one global lock and retries in strict. Write it from a `BackgroundTasks` task after the response, also for the 404. Test with an `audit` that blocks: the route still answers - cost if wrong: a crash in between loses one audit row, never a page.
- [integrator] Both rows stay, as both briefs ask, and differ by `action`: `delete_user` here, written in `UserService.delete_user` after the commit for every caller; `DELETE /api/v1/users/me` in 08.14's route. Both carry `erasure_request_id`, so a report counts distinct ids. 08.14's test stubs `delete_user`, so it needs its own row - cost if wrong: one row too many per deletion.
- CLI: in strict a bad or missing audit key stops the command before it writes anything (`AuditConfigError` joins `_SAFE_ERRORS`; its text holds no key). Outside strict it logs one warning and goes on; `audit()` never raises.
- `set_on_call_status`, `assign_patient` and the consent route are audited only on success. Refusals of `audit_phi_access` routes are recorded by the dependency itself.
- `actor_type` for the CLI is `system`; for a deletion with `user_request` it is `user` with the user's own id.

**Must do**
- In the CLI, audit before `close()` runs and keep it inside the existing `contextlib.redirect_stdout`. An interrupt during the audit must not lose the printed link: put the call after `created` is known, inside the same protection as the assignment.
- Use only keys of `ALLOWED_DETAIL_KEYS`; `stores` is comma-joined (no spaces, or it is stored as `[REDACTED]`).
- Real token test: one case without `dependency_overrides`, with a real access token through both dependencies.

**Hand-offs:** none open addressed to it.

**Traps:** import the module (`from solace_security import audit_runtime`), never the function. [integrator] The three GET dependencies write after the response was sent (FastAPI 0.133, checked in `fastapi/routing.py`), so an audit outage does not slow a profile read; it holds the request's task a little longer.

**Proof:** the new file, user-service suite, `tests/realinfra/accounts-roster-consent-erasure/test_mvp_105_provision_cli_pg.py`, `tests/contracts`, `tests/bootstrap -k user-service`.

## WS-14.19 (ready-with-addenda)

**Stale or wrong in the brief**
- Facts hold. `get_progress` has no caller and no test.
- `ServiceIdentity` and `ServiceTokenManager` lose their last use, `service_auth_headers` stays. `self._token_manager` and its construction in `__init__` go too, with the warning `service_token_manager_init_failed`. Simplify the `try` import to a plain import: `_send_verification_email` already needs `service_auth_headers`. `datetime` in the imports may become unused.
- `test_mvp_035_verification_email.py` and `test_mvp_103_roster_api.py` use the token manager of `solace_security`, not this one: no edit.

**Files to declare:** the brief's, plus `docker-compose.yml` (remove line 383, `USER_SERVICE_THERAPY_SERVICE_URL`) and `deploy/env/env-contract.yaml` (line 658: `retired: true`, as line 672 does). Follow the way the other retired rows are handled; `test_no_code_reads_a_retired_name` then guards it.

**Real dependencies:** none that is open. 14.6 is done; 14.10 (W2) shares `service.py` only. Earliest free slot of the user lane.

**Rulings**
- `avatar_url`: parse with `urlsplit`; require scheme `https`, a hostname, no user or password, no whitespace, no control character and no backslash. An invalid port or IPv6 text raises in `urlsplit`: turn it into the same fixed message.
- `bio`: turn `\r\n` into `\n` first, then refuse other control characters (Unicode category `Cc` except `\n`, `\t`) and `<`, `>`. A client on Windows would otherwise get 422 for a line break - cost if wrong: one line.
- Fixed validator messages that never quote the value.

**Hand-offs:** none. **Trap:** these rules sit on the request model only. Do not put them on the `User` entity: it is built from every stored row, and an old value would make the account unreadable.

**Proof:** the new file (add a `\r\n` case and a bad-port case), user-service suite, `tests/deploy/test_env_contract.py`, `tests/build` (lint gate).

## WS-14.20 (ready-with-addenda)

**Stale or wrong in the brief**
- Facts hold: the route is role-only today (`api.py`, `get_user_by_id`). `authorize_subject` and `SubjectAccessChecker` come with 07.8.
- `ServiceState` has no `subject_checker`. Read it with `getattr(request.app.state.service, "subject_checker", None)`; `main.py` needs no edit.
- The brief forgets the audit of this read. After D-21 it is the only cross-user PHI read of the service.

**Files to declare:** as in the brief. No existing test calls `GET /users/{uuid}`. `test_mvp_107_identity_split.py` pins the path `/users/{user_id:uuid}`: keep it.

**Real dependencies:** 07.8 (hard; its own dependencies 07.1, 07.4, 13.3, 05.2 are all done, so 07.8 can be built now) and 09.12 for the audit. 14.18: lane order only.

**Must do**
- Add `Depends(audit_phi_access("user_profile", subject=lambda r: str(r.path_params["user_id"])))`. The `:uuid` converter gives a `UUID` object, so `str()` is needed.
- Call `authorize_subject` in the route body before any repository call. Then an unknown id and a foreign id both give 403, and the refusal is audited as `DENIED`.
- Add cases: an acknowledged episode within 72 h gives 200; role `system` gives 403; a checker that raises gives 5xx, never 200.

**Rulings**
- Admins and `system` lose this read (D-21). safety-service's `ClinicianRegistry._fetch_clinician` calls the route without a token and gets 401 already; WS-12 retires it (D-28). No other caller exists - cost if wrong: one clinician lookup, which already fails.

**Hand-offs:** none. **Trap:** the fixture's `asyncio.run` closes the loop policy's loop; if other tests of the file need one, copy the `_own_event_loop_policy` fixture of `test_mvp_105_provision_cli.py`.

**Proof:** the new file, user-service suite; the `unassigned_clinician` case of WS-05.15.

## WS-14.22 (ready-with-addenda)

**Stale or wrong in the brief**
- `normalize_locale` does not exist yet; 08.7 (W2) adds it to `src/domain/entities.py`. Today the entity accepts only `xx-XX`.
- **"`User.locale` is always canonical" is not true in Postgres.** `UserService.update_user` validates on the entity, then hands the caller's raw values to `update_profile`. The brief's service test is green only because the in-memory row validates again. Fix in `update_user`: after `user.update_profile(...)`, take `{name: getattr(user, name) for name in filtered_updates}` and persist those.
- An empty string: the route drops only `None`, so the validator must reject `""`. `normalize_locale("")` raises, as the brief expects.

**Files to declare:** the brief's, plus `services/user-service/src/domain/service.py` (that one line) and a case in `tests/realinfra/accounts-roster-consent-erasure/test_ws14_f2_column_updates_pg.py` or a small new `_pg` file: `update_user(locale="fr_fr")` stores `fr-FR` in the column.

**Real dependencies:** 08.7 (W2, hard). 14.19: lane order only (same model class). 08.21 and then 11.21 use the result.

**Rulings**
- The 422 comes from the request model with a fixed message; the message must not quote the value.
- No list of allowed countries here: an unknown but well-formed locale is stored, and the generic crisis fallback handles it (D-29).

**Hand-offs:** none open. The parity test with `solace_clinical.canonical_locale` belongs to 08.7 (W2 ruling) and 08.21. **Trap:** `Locale` in `value_objects.py` is a third, stricter grammar without a caller; leave it, and do not import it.

**Proof:** the new file, user-service suite, the real-infra case.

## Work no task owns

- `erase_user_events` (06.11) may delete a crisis event that was not delivered yet; see 14.13. Needs a line in the 06.11 dispatch.
- Nothing warns when an erasure stays in `fanout` for more than 24 hours (D-24). The plan calls it a W5 candidate. Proposed: a gauge `solace_erasure_oldest_open_seconds` in user-service plus one alert rule, before real users; a manual check of the admin route until then.
- `erasure_requests` and the status route need a page in `docs/runbooks` (how to read it, what to do with a parked `user.deleted` dead letter). The reaper gives up after 10 redrives.
- R-14-4 (retire `FERNET_FIELD_KEY` and `USER_SERVICE_FIELD_ENCRYPTION_KEY`) has no W3 task. Natural owner: WS-03.15.
- `USER_SERVICE_NOTIFICATION_SERVICE_URL` has no reader any more but is still in compose and the contract (`handoffs.md`, from WS-14.6 and WS-03.6). WS-03.15.
- A clinician's own account deletion takes them off call without a sign to anybody. The roster can become empty; only the pager's fallback shows it.
- WS-08's request R-10 (W4): the erasure stores `identity_mfa` and `identity_reset_tokens`. The users row is never hard-deleted, so no cascade removes those rows. No WS-14 task has it; give it to WS-08.17 and WS-08.18.

# Area: orchestrator-notification-safety


Checked 2026-12-23 against `fc83e0e`, the held patches WS-10.2 to 10.6 and 09.7/09.8, and the running lanes `orc3` (WS-11.4), `ws075` (WS-07.5),
`ws048` (WS-04.8) and `ws1312` (WS-13.12). I read code and ran no test. Read after the brief and `phaseB-common.md`; where this file corrects the brief,
it wins. A proposed ruling counts only once it is in `ledger/progress.md`. Crisis phrases are cited by rule or test id only.
No task here needs AWS and no task needs an owner answer.

## Order and shared files

| Lane | Order | First possible start |
|---|---|---|
| Orchestrator edge | 11.19, 11.16, 11.17, 11.18, 11.20, 11.21 | 11.19 as soon as 11.7, 10.10 and 11.15 are in |
| Safety | 12.12 | codec half after 12.9, 12.10, 09.7, 04.8; erasure half after 14.13 |
| Notification | 13.14, 13.15 | 13.14 store half after 13.12; wiring after 14.13 and 09.17. 13.15 after 09.11 |

- The plan's chain 11.15 > 11.16 > ... > 11.21 is mostly lane order: all six edit the WS handler in `api.py`. 11.19 has no real need for 11.16 to 11.18, so use it
  as the first (small) task while the platform tasks (06.11, 09.11, 14.13) are still open.
- **Longest wait:** 14.13 needs 06.11 and 09.11 (after 09.9, 09.10). 11.18, 12.12 and 13.14 all wait for it. 11.20 waits for 08.13 (after 08.12, 14.17, 14.16).
- `docs/api/orchestrator.md` (made by 11.15) lists W3 behaviour as "planned". 11.16, 11.17, 11.19, 11.20 and 11.21 each move their own part to "live". Only 11.19 declares
  the file in its brief: **declare it in all five.**
- `tests/contracts/expected_failures.yaml` and one producer test per service: see "Erasure contract" below (11.18, 12.12, 13.14).

## Applies to every task here

- Paths and commands: `/home/user/Solace-AI`, `PYTHONPATH="$PWD:$PWD/src" ENVIRONMENT=test TELEMETRY_ENABLED=false .venv/bin/python -m pytest <path> -o "addopts=" -p no:logging -q`,
  `python3 docs/mvp/exec-state/tools/mvp_exec.py checkpoint "<task>:head"`. No git writes.
- Log `error_type` only. Never log a token, the subprotocol list, a frame, a user id next to a crisis level, or `str(e)`.
- **WS test tokens.** The briefs' fakes return `payload={"sub": ...}` (a dict). From 11.20 on the handler builds a principal with
  `AuthenticatedUser.from_payload(result.payload)`, which reads attributes, so a dict raises. Do not make the handler accept dicts. Put one helper in
  `services/orchestrator_service/tests/conftest.py` (11.8 creates that file) that returns
  `AuthenticationResult.ok(sub, TokenPayload(sub=sub, type=TokenType.ACCESS, exp=<now+600>, cns=..., loc=...))`, and use it in all new files, in
  `test_mvp_072_ws_protocol.py`, `test_ws_replay_endpoint.py` and the WS cases of `test_mvp_070_thread_ownership.py`. Do this in the first task of the lane.
- **Refused messages:** never call `graph_builder.crisis_for_refused_message` from a route. Use WS-11.4's `_crisis_of_refused(graph_builder, user_id, [(text, session_id)], answer_by, turn_id)`
  in `api.py`: it screens long text off the event loop, pages also when the client leaves, and still gives resources when the builder fails. Its channel is
  fixed to `rest` today; WS-11.5 adds the parameter. The briefs' assertions on `b.refused` still hold through it. Mint ids with `mint_id()`, not `uuid4()`.
- [integrator] WS-14.13 now has a helper for the lines below, `watch_late_consumer(runtime, group_id)`. Use it when it is there.
- **Erasure consumer (11.18, 12.12, 13.14).** `register_user_erasure_consumer` takes only the plane. The runtime registered the plane's tasks before your subscription, so the new
  group's task is not watched. Copy the pattern of `services/notification-service/src/main.py::_start_crisis_consumer`: after subscribing, take
  `plane.long_running_tasks()["consumer:solace-group-erasure-<service>"]`, call `runtime.register_background_task(name, task)`, then `runtime.register_shutdown("erasure_drain", plane.stop)`.
  `runtime.event_plane` can be None outside strict: log one warning and boot. In strict the runtime already refuses to start without it.
- **Erasure contract (WS-05.14).** It creates `tests/contracts/events/<svc>__user/user.erasure.completed.json` and an entry per producer in `tests/contracts/expected_failures.yaml`, and expects each
  PHI service to add a `verify_event_producer` test. No brief here says so. Each of the three tasks adds that test to its own suite and removes its own entry. If 05.14 has not landed, hand it over.

---

## WS-11.16 (ready-with-addenda)

**Stale or missing in the brief**
- Today's handler closes 4001 and answers `{"type":"error","message":...}`. 11.5 rewrites it (4401, frame builders). Start only from the 11.15 tree.
- **An idle socket is never closed.** The brief checks only when a frame arrives. `WS-05.16` (W3 E2E) requires that an open socket closes with 4401 within 10 s after a consent is revoked, and
  D-24 wants a deleted user's sockets closed. See ruling 1.
- The brief does not say what a good `auth` frame gets as an answer, or what happens when it arrives after the old token expired.
- `services/orchestrator_service/tests/test_mvp_072_ws_protocol.py` pins `auth` as `UNSUPPORTED_FRAME` if 11.5 followed its addendum. That case changes here.

**Files:** `src/api.py`, `src/websocket.py` (`parse_client_frame` must accept `auth`), `docs/api/orchestrator.md`, the new test, `tests/integration/test_websocket_revocation.py` (port to the live handler, see 11.17), `tests/conftest.py` (helper), `test_mvp_072_ws_protocol.py`, `test_ws_replay_endpoint.py`,
`test_mvp_070_thread_ownership.py`: their JWT mocks must answer more than one call (`return_value`, not a one-item `side_effect`).

**Real dependencies:** WS-11.5 and WS-07.5 (W1: session revocation, 0.5 s limit, D13 fail-open); **WS-11.7** and **WS-11.12** (W2: both rewrite the same loop). 11.15 is lane order.

**Rulings to take**
1. Re-check an idle socket every 5 s. Keep one receive task and wait with `asyncio.wait({task}, timeout=5)`; never cancel `receive_text` to wake up, or a frame can be lost. The 300 s idle close stays. Why: revocation and deletion
   must end an open socket. Cost if wrong: two Redis reads per socket every 5 s.
2. A frame of type `auth` is validated with the **new** token only. So a client may re-authenticate after expiry as long as the socket is still open, and the brief's mock list (one answer per frame) fits. A bad or foreign token closes 4401. If good,
   replace the token and the principal (`cns`, `loc`) and answer `{"type":"auth.ok"}`. Why: the client has to know when to send the next message. Cost: one frame type to document.
3. An exception from the validator counts as a failed validation (access fails closed); the message is still screened first.
4. When `screen_local(content)` is ELEVATED or above, wait at most 0.2 s for the revocation lookup, then decide with the synchronous `validate_access_token` (signature and expiry). Why: 0.5 s plus the turn's 2.8 s breaks the 3 s
   bound when Redis hangs, and D13 lets the token through anyway. Cost: a revoked token gets one crisis answer.

**Traps**
- Order for one chat frame: size, validation, rate, thread, turn. Every refusal screens the text first.
- A turn takes up to 20 s; validate before it, not after. Do not send `AUTH_EXPIRED` between `safety.alert` and `chat.response` of a turn that already started.
- Only the socket's validated `sub` goes to the refused-message screen, never a `sub` from a token that failed.
- The legacy `{type:'message', message}` alias needs the same path. An unknown or malformed frame with a failed token: error, 4401, no screen (there is no text).
- On close, still flush 11.12's per-connection memory writer (at most 2 s).

**Tests to add:** idle revocation closes within the interval (inject 0.05 s); re-auth after expiry keeps the socket; `auth` with a refresh token closes 4401; the legacy alias on an expired token gets the alert first; a validator that raises; a hanging validator does not delay the crisis answer beyond 0.2 s.
**Hand-offs:** none by id. `handoffs.md` has no open line for it.
**Proof:** the new file, the orchestrator suite, `tests/contracts`, `tests/integration/test_ws_thread_continuity.py`.

## WS-11.17 (ready-with-addenda)

**Stale in the brief**
- "Not a prerequisite: `--ws-max-size`": it exists. `services/orchestrator_service/Dockerfile:31` has 16384, pinned by `tests/build/test_mvp_211_container_entry.py:33`. Uvicorn closes a larger frame with 1009 before any code of ours runs.
- `WsLimiter.register(user_id, connection_id)` stores no socket, so `close_user` (used by 11.18) could close nothing. Signature: `register(user_id, connection_id, *, closer: Callable[[int], Awaitable[None]] | None = None) -> bool`.
- "Oversized frame: `INVALID_FRAME`" with no screen contradicts IF-12 and OPEN-ITEMS R-16. See ruling 1.
- `src/config.py` holds a second, unused set of limits (`WebSocketSettings`: 5 sockets, 65536 bytes) read only by the dead `ConnectionManager`. Remove it with its accessor and the line in the config summary.
- **The brief misses a pinned test outside the service:** `tests/integration/test_websocket_revocation.py` drives `ConnectionManager.authenticate_token` with a blacklist that only works asynchronously (a revoked token on the WebSocket, an M1 gate finding). Do not just delete it. Port it to the live handler with a real `JWTManager`: a token
  revoked before the handshake gives 4401, one revoked while the socket is open gives `AUTH_EXPIRED` and 4401. Port it in 11.16, delete the old import here.

**Files:** the brief's list, plus `src/config.py`, `docs/api/orchestrator.md`, `tests/integration/test_websocket_revocation.py`; the controller updates OPEN-ITEMS R-16. In `services/orchestrator_service/tests/test_infrastructure.py` the whole `TestWebSocketModule` class goes (9 cases, `ConnectionState` included) and `test_websocket_settings_defaults` (line ~42); ledger the count.

**Real dependencies:** 11.5, 11.12 (W1/W2 handler), `runtime.redis` (done). 11.16 shares the loop.

**Rulings to take**
1. A frame over the limit is screened like an over-long REST message (`_crisis_of_refused` on the `content`, or on the raw text when it does not parse), sends `safety.alert` when there is one, then `INVALID_FRAME`. This closes R-16 for 8 to 16 KB. Above 16 KB
   the server closes with 1009 unscreened: leave the flag, document that clients cap a message at 4000 characters. Cost if wrong: one Dockerfile flag and its test.
2. The limit counts UTF-8 bytes and stays 8192 (IF-12). A legal 4000-character message in a non-Latin script can exceed it; the client then uses REST. Document it. Cost: one default to raise.
3. A Redis error or a wait over 0.2 s at runtime lets the socket and the message through, with a counter and one warning (D-26: chat is open). Only a strict **start** without Redis raises `StartupDependencyError("ws_limiter", ...)`. Cost: no limit during an outage.
4. Sockets are kept in a sorted set per user with an expiry score of 60 s, renewed every 20 s by one registered background task for this process's own sockets. Why: with a set and a 300 s TTL, a crashed or redeployed orchestrator locks its users out of chat for minutes. Cost: one Redis write per 20 s.
5. Count every non-chat frame per connection in memory and close 4429 above 120 a minute: since 11.16 each ping costs a Redis read. Cost: one constant.

**Traps**
- Fourth socket: accept, then close 4429 with a reason and **no** error frame. The test expects the first `receive_json()` to raise.
- Second breach: `safety.alert` when there is one, then close 4429 **without** a second `RATE_LIMITED` frame, or the brief's last two tests hang or miss the exception. "Second breach" is per socket and window.
- Count the message before the turn; the limit is per user across sockets. Use one Lua script or a pipeline for `INCR` + `EXPIRE`, so that a crash in between leaves no key without expiry.
- `release` goes into the handler's `finally`, also when the bind or the consent check refuses.
- `close_user` can run while the handler is inside a turn. The handler's next send then raises; treat it as a disconnect, not as `INTERNAL`, and do not page again.
- Two settings (`ORCHESTRATOR_WS_MAX_FRAME_BYTES`, `ORCHESTRATOR_WS_MESSAGES_PER_MINUTE`) have no row in `deploy/env/env-contract.yaml`. Keep code defaults and hand the rows to WS-03; do not edit compose here.

**Hand-offs:** `handoffs.md:101` names "WS-11.3 or WS-11.17" for the REST 429 hook. WS-11.3 (W1) owns it by its readiness section. Check that it is there; if 11.3 landed without it, it must be built here with `src/solace_security/rate_limit.py` declared, because a rate-limited crisis message over REST would page nobody. Tick the line either way.
**Tests to add:** an oversized frame with crisis text gets `safety.alert` first; Redis that raises lets chat through; a stale entry expires; `close_user` closes both sockets of a user; strict without Redis refuses to start.
**Proof:** the new file, the orchestrator suite, `tests/bootstrap -k orchestrator`, `tests/build/test_mvp_211_container_entry.py`.

## WS-11.18 (ready-with-addenda)

**Stale in the brief**
- Both tests bind `thread_id="t1"`. 11.7's validator allows only a UUID string or `<user>:<session>`. Use a fixed UUID.
- The real-infra test passes `u.password` from a percent-encoded DSN. Unquote user and password, or use `PostgresThreadRegistry()`: `pg_migrated` already registers the `default` pool as `solace_app`.
- It calls `get_phi_codec()`, a process singleton: call `reset_phi_codec()` before and after and `chdir` to `tmp_path`, as in the 10.10 section.
- `purge_caches` runs **after** the erasure (14.13: stores, event rows, purge). A socket or a queued message can start a turn in between and write the thread again. See ruling 1.
- The purge must drop "the user's replay buffers", but `InMemoryReplayBufferStore` has only `clear(key)`. Add `drop_user(user_id)` (keys start with `<user_id>:`).

**Files:** the brief's list, plus `src/replay_buffer.py`, `tests/test_ws_replay_buffer.py`, `tests/test_mvp_016_runtime_adoption.py` (`_FakeRuntime.event_plane`, tasks), the producer contract test and `tests/contracts/expected_failures.yaml`.

**Real dependencies:** **WS-11.7** (`list_threads`, `delete_user_threads`) and **WS-10.10** (`delete_threads`, itself after 10.9, 09.7, 04.8), both W2; WS-14.13 with 06.11 (W3); WS-11.17 for `close_user`.
`build_orchestrator_erasure` and its unit test need only 11.7 and 10.10, so they can be built before 14.13; only the `main.py` wiring waits.

**Rulings to take**
1. `build_orchestrator_erasure(*, registry, graph_builder, close_sockets=None)`: the checkpoint store first closes the user's sockets (4401), then lists and deletes. `purge_caches` closes again. Why: otherwise a deleted user's thread can come back. [integrator] 08.8 revokes the tokens only after `delete_user` has committed `user.deleted`, so a REST turn can still start for a moment; WS-14.F3's repeat removes what it writes. Cost if wrong: one extra argument.
2. A checkpoint without a registry row (a turn that ran while Postgres was down, 11.7 ruling 2) cannot be found by user. In the shared post-turn helper of 11.12, when the thread was not bound, try `bind_or_verify` once more before `record_turn`. What still slips through is ciphertext
   and goes with the 30-day janitor. Cost: one query on a rare path.
3. Stale `orchestrator_threads` rows (suggested to this task by the W2 file) are not cleaned here: RLS hides them from a sweep, a policy needs a slot change, and the rows hold ids only. Move it to W4. Cost: small rows stay.

**Traps**
- Order is checkpoints, then threads. If the first fails, the rows must stay, or a retry finds no ids. `UserDataErasure` runs the second store even when the first failed: the threads deleter must therefore refuse (raise) when the checkpoint step of this run failed. The brief's second test does not check it; assert that the row is still there.
- `delete_threads` waits for each `_thread_lock`; a turn can hold it for 20 s. The consumer's handler limit is 30 s. Close the sockets first and delete the threads concurrently, at most 4 at a time.
- Do not drop crisis pages that wait in `CrisisPublishRetrier`: they are the one thing about this user that must still go out.
- One consumer group means one process gets the event. With several workers only that one closes its sockets; the others close through 11.16's 5 s re-check. One worker is the W2 rule.
- `delete_threads` has no owner check in SQL. Never expose it on a route.

**Tests to add:** failed checkpoint delete keeps the thread rows and the retry finishes; a second run deletes nothing and succeeds; a socket open during the erasure is closed before the delete; another user's sockets stay open.
**Hand-offs:** none by id; the erasure rows of `handoffs.md:110` belong to WS-14.
**Proof:** both new files (Docker, `SOLACE_REQUIRE_REALINFRA=1`), `tests/realinfra/orchestrator-edge-contracts`, `tests/realinfra/orchestrator-graph-crisis`, the orchestrator suite, `tests/bootstrap -k orchestrator`, `tests/contracts`.

## WS-11.19 (ready-with-addenda; may go first in the lane)

**Stale in the brief**
- 11.7 sends `connected` and then binds, so that a database problem never delays the first frame. `last_turn_id` needs the binding first. See ruling 1.
- `docs/api/orchestrator.md` does not exist before 11.15.
- `assert_replay_allowed(environment=...)` must also look at the bare `ENVIRONMENT` (`is_strict_environment(environment) or is_strict_environment()`).

**Files:** the brief's list, plus `tests/test_ws_replay_endpoint.py` and `tests/test_mvp_072_ws_protocol.py` if they compare the whole `connected` frame, `tests/contracts/client__orchestrator/*` only if a file pins it (additive fields, WS-05 owns it).

**Real dependencies:** **WS-11.7** (`ThreadBinding.last_turn_id`, `record_turn`), **WS-10.10** (`get_thread_messages`), **WS-11.15** (the document). Not 11.16 to 11.18.

**Rulings to take**
1. Look the binding up before `connected`, for at most 0.5 s with `asyncio.wait` (not `wait_for`). On a failure or timeout send `connected` with `last_turn_id: null` and bind again per frame as in 11.7. `null` means "none or unknown": the client then reads the history. Cost if wrong: half a second on a broken database.

**Traps**
- `record_turn` runs after the reply. The handler must await it before it reads the next frame, or the second connection in the brief's test can see the old value.
- Only this socket's thread; a frame with another `thread_id` does not change `last_turn_id`.
- Log or send nothing else from the binding (provider session ids stay inside).

**Tests to add:** a hanging registry still sends `connected` within 0.6 s; own environment lax and bare `ENVIRONMENT` production refuses replay.
**Hand-offs:** none. **Proof:** the new file, `tests/test_ws_replay_*.py`, the orchestrator suite, `tests/bootstrap -k orchestrator`.

## WS-11.20 (ready-with-addenda; do not land before 08.13 and the harness change)

**Stale or missing in the brief**
- **It would turn every E2E chat red.** `make_user` in `src/solace_testing/e2e.py` records no consent, and no W3 brief changes that (05.16 writes the red consent journey only). After 08.13 every token carries `cns: {ok: false}` for such a user, and `ok: false` is refused in dev too. See ruling 1.
- `is_strict_environment()` alone is not enough: strict is the service's own environment OR the bare one. In `api.py` use `is_strict_environment(os.getenv("ORCHESTRATOR_ENVIRONMENT", "")) or is_strict_environment()`; importing `main` would be a cycle.
- No WS test is given. The handshake refusal, the re-auth case and the locale of the frame need one.
- 11.4 already has `_refusal(...)`, which screens and builds `{error, crisis}`. Use it with 403; do not write a second one. It screens a batch once and pages once for the most urgent message, which replaces the brief's "for each item".

**Files:** `src/api.py`, `docs/API-HANDOFF.md`, `docs/api/orchestrator.md`, the new test, and any case in `tests/test_mvp_016_runtime_adoption.py` that posts chat under a strict environment
(its principal needs `cns`).

**Real dependencies:** WS-07.2 (done), **WS-08.13** to land (without the issuer a strict stack refuses all chat), WS-14.17 for the consent route. Code and unit tests can be built any time after 11.4 and 11.5. W2: only the handler of 11.7/11.12/11.14.

**Rulings to take**
1. [integrator] `make_user(..., consents: bool = True)` is slice 05.16a, not this task: it records the four `REQUIRED_CONSENTS` and logs in after that. This task may be built before, but lands after 05.16a, 14.17 and 08.13. Cost if wrong: one helper argument.
2. The gate covers `/chat`, `/batch` and the WebSocket. `/sessions`, history and `/agents` stay open: a person who withdrew consent may still read their own data. Cost: one dependency to add.
3. Check consent again on every `auth` frame: not ok gives `CONSENT_REQUIRED` and 4403. Why: a refreshed token can carry a withdrawn consent. Cost: none.
4. Consent is checked before the thread check and after body validation (a bad body is already screened by 11.4's 422). Cost: none.

**Traps**
- `ok` must be `is True`; a string or 1 is a refusal. The orchestrator does not compare `version`; user-service did.
- A missing claim outside strict: allow, and warn once per process, not per message.
- An on-behalf-of service token has `cns=None` and is refused in strict. That is right; no service calls `/chat`.
- WS refusal: accept, send the error frame, close 4403. This is the one case where `connected` is not the first frame; document it, and tell clients to show the static resources of the app, because no message was screened.
- After 04.9 an `HTTPException` with a dict detail keeps only `code`, `message` and `crisis`. `JSONResponse` through `_refusal` avoids the question.
- The 403 must not go through the rate limiter's body.

**Tests to add:** WS without consent (error, 4403, no turn); re-auth with a withdrawn consent; a batch with the crisis text in the last item gets one page and its `crisis`; own environment strict under a lax bare one; `ok: "true"` refused; history still 200.
**Hand-offs:** none by id. **Proof:** the new file, the orchestrator suite, `tests/contracts`, `tests/solace_testing`; then the whole E2E set once in dev and strict at the barrier.

## WS-11.21 (ready-with-addenda)

**Stale in the brief**
- `test_d29_edge_fallback...` fails for the wrong reason: its `FakeBuilder.crisis_for_refused_message` returns None, and 11.4's `_page` treats None as "screened, no crisis" and returns no resources. Let the fake raise the same exception when `exc` is set; then `_local_crisis` answers.
- The edge has more places than the brief names. In `api.py` the locale must go through `_message_sender` (its tuple) and `_MessageRoute` (422), `_refusal`, `_answer`, `_crisis_of_refused`, `_page_refused`, `_page`, `_local_crisis` (today `resolve_locale(None)`), and 11.14's refused batch. Any one left out serves the en-US number to a user in another country.
- `bind_or_verify(thread_id="t1")`: use a UUID (11.7).
- **The 429 body** still serves en-US: `src/solace_security/rate_limit.py::_over_limit_body` calls `crisis_resource_set()` without a locale, and 11.3's hook screens without one. `handoffs.md:104` gives this to "WS-11.21 / WS-07.12"; the 07.12 brief does not have it. Do it here.

**Files:** the brief's list, plus `docs/api/orchestrator.md`, `src/solace_security/rate_limit.py`, `tests/solace_security/test_rate_limit_middleware.py` and `test_mvp_101_install_rate_limiting.py` (they pin the 429 body), and 11.3's test of the hook. `rate_limit.py` is a platform file: check that no other lane holds it.

**Real dependencies:** WS-07.12 (`TokenPayload.loc`, `AuthenticatedUser.locale`), **WS-11.9** (W2, the therapy message body and `message.json`), WS-10.5 (held patch: `run_turn(locale=)`, state key `locale`). WS-08.21 is needed only for the live effect, not for the code.
[integrator] No order towards WS-15.23: therapy's `MessageRequest` ignores unknown fields today, and an absent `locale` means en-US there. Whichever lands second runs `tests/contracts` again.

**Rulings to take**
1. In the 429 path, take `loc` from the already verified token when the principal resolver has it; an invalid or missing token means None. No second verification. Cost if wrong: en-US resources, as today.

**Traps**
- Pass the raw claim. Only `run_turn`, `crisis_for_refused_message` and the edge fallback resolve it. `None`, `und` and an unknown tag must all reach `resolve_locale`.
- After a WS `auth` frame use the new token's locale (11.16).
- `therapy_agent`: `state["locale"]` is already resolved. Do not call `resolve_locale` again; it counts a fallback metric.
- Never log the locale together with the user id or the message.
- Keep `locale` optional in `message.json`, or 15.11's provider check fails until 15.23.

**Tests to add:** 422, 404, 429 and the batch refusal with `fr-FR`; WS re-auth changes the locale; the raw claim `und`.
**Hand-offs to tick:** `handoffs.md:104`. **Proof:** the new file, the orchestrator suite, `tests/contracts`, `tests/solace_security`, `tests/integration/test_therapy_flow.py`.

---

## WS-12.12 (ready-with-addenda)

**Stale in the brief**
- `purge_user_count` must be `async`: `UserDataErasure` awaits every deleter.
- `SafetyService` after WS-12.9 also holds the last turn id per user (same-turn idempotency) and the **queue of crisis records that could not be stored**. The brief purges only the three old dicts. See ruling 2.
- WS-04.15 is done: `_PHI_VIA_RUNTIME` exists in `tests/integration/test_phi_encryption_activation.py`. Moving safety empties `_PHI_ENCRYPTING`; keep the set as `set()` and update the docstring (the legacy route has no user left).
- `configure_phi_encryption` is at `main.py:173-184`. After it goes, the strict PHI failure is the runtime's codec load (WS-04.8), not this module.
- Expected RED text: today's builder asks for five repositories, and two of their tables exist in no migration.

**Files:** the brief's list, plus
- `services/safety_service/src/domain/factory.py` (if the repository gets the codec as an argument)
- `services/safety_service/tests/test_mvp_088_strict_escalation_repository.py`: `test_ws_12_1_strict_phi_encryption_failure_stops_the_boot` tests the removed block; replace it by a case that the module has no legacy activation. The fixture patch at ~204 goes too.
- `services/safety_service/tests/test_postgres_escalation_repo.py`: the round trip compares a plaintext `reason`; it needs the three `ENCRYPTION_*` test values and `reset_phi_codec()`.
- `tests/realinfra/safety-detection-lexicon/test_mvp_041_safety_rls.py::test_mvp_041_erase_user_data_leaves_no_crisis_row_behind`: it imports `erase_user_data` and expects that the escalation row is **deleted**. Rewrite it on the new builder under `acting_as_user`; the row is now pseudonymized.
- 12.9's `test_mvp_081_088_escalation_outbox_txn.py` if it reads `reason` with SQL; the producer contract test and `tests/contracts/expected_failures.yaml`.

**Real dependencies:** WS-12.9 and 12.10 (W1, they rewrite `escalation.py`, `service.py`, `main.py`); **WS-09.7** and **WS-04.8** (W2, held); WS-14.13 with 06.11 and 09.11 (W3). WS-09.17 is optional. WS-09.15 waits for this task.
Split if 14.13 is late: codec, repository and removal of the legacy block first; erasure wiring second.

**Rulings to take**
1. **A page never depends on encryption.** If `encrypt` fails, store the fixed text `reason_unavailable` with `encryption_key_id` NULL, log CRITICAL without the reason, and go on with the record and the publish. Why: record and page are one transaction (12.9), and `reason` only repeats the codes of `crisis_level` and
   `categories`, which are stored in clear. Cost if wrong: rows with a useless reason until the key is repaired.
2. Register `safety_in_memory_state` first. Its deleter runs `retry_pending_records()` once; if a record of this user is still waiting, it raises, so the erasure is retried. Then it drops history, risk history, cache and last turn id. Then assessments, plans, and `escalations` last. Why: a record that is stored after the
   pseudonymization keeps the real id, and dropping it would lose a page. Cost: the erasure waits for the outage to end. The brief's test compares a set, so the order is free.
3. `safety_events` and `contraindication_checks` (crisis data, FK to `users` with RESTRICT) get their own stores in `SafetyClinicalTablesEraser` (`handoffs.md:282`); `risk_factors` goes by cascade with the assessments. Change the brief's store set to six names. Nothing writes these tables today, but an erasure must not
   report complete while they can hold a row. Cost if wrong: two DELETEs that find nothing.
4. `context` is stored as `{}` always and is not encrypted. If 12.9 still takes a caller's `context` on `/escalate`, drop it with a count in the log. Why: IF-13 lists it as PHI and nothing reads it. Cost: a field to add later.
5. Use `solace_security.phi_codec.crisis_pseudonym` when WS-09.17 has landed, else the brief's `search_hash` form. The two are equal; a test must say so, because notification uses the first. Cost: none.
6. An old `reason` that cannot be decrypted during pseudonymization is replaced by `reason_unavailable`; it does not stop the erasure. Cost: one code string lost.
7. Delete `erase_user_data`: no caller outside tests, and 14.13's helper supplies the user context.

**Traps**
- 12.9's raise of a stored row (same turn, higher level) also writes `reason`: encrypt there too, with the key id.
- AAD owner: `user_id` of the row. After pseudonymization it is the pseudonym, so read the owner from the row, never from the caller.
- Build the codec with `get_phi_codec(strict=...)`, lazily, not at import and not once per row.
- `PHIDecryptError` on a read must raise, not give an empty reason. Rows from before this task hold plaintext: strict refuses them. There are no real rows; say so in the report.
- The clinical tables are under FORCE RLS: in the wrong context a DELETE removes 0 rows and looks fine. `SafetyClinicalTablesEraser` opens `acting_as_user(user_id)` itself, and refuses a non-UUID.
- `SELECT ... FOR UPDATE` the rows, then one UPDATE each in the same transaction. A second run finds none and returns 0.
- `correlation_id` stays; it links to nothing personal after the erasure.

**Tests to add:** encrypt failure still records and publishes; a pending record blocks the erasure and the retry completes it; codec key id written on insert and on a raise; a `safety_events` row is gone; plaintext never appears in `event_outbox` or logs of the turn; restart reads old rows after a key rotation (retired key).
**Hand-offs to tick:** `handoffs.md:281`, `:282`, the safety half of `:137` (the notification half is WS-13.14), `:403` (no legacy `FieldEncryptor` rows: nothing in the service wrote ClinicalBase rows; confirm in the report). `:110` belongs to WS-14.
**Proof:** both new files (Docker), the safety suite, `tests/integration/test_phi_encryption_activation.py` with `test_safety_service_e2e.py`, `tests/realinfra/safety-detection-lexicon`, `tests/bootstrap -k safety`, `tests/contracts`.

---

## WS-13.14 (ready-with-addenda)

**Stale in the brief**
- Missing dependency in the header: **WS-09.17** (`crisis_pseudonym`). Compose and the env contract already give notification-service the salt (`services: *app`; `docker-compose.prod.yml:98`).
- `crisis_pseudonym` decides strictness from the bare `ENVIRONMENT` only. Under `NOTIFICATION_SERVICE_ENV=production` with a lax bare value a missing salt would pass. Ask 09.17 for `crisis_pseudonym(user_id, *, strict: bool | None = None)`, as `get_phi_codec` has, and call it with `strict=_is_strict(SETTINGS)`. If 09.17 landed without it, check the salt's length in `main.py`.
- `build_stores` returns in-memory stores in dev; `erase_subject`, `delete_risk_window` and `pseudonymize_user` go into both implementations **and** the two Protocols, with cases in `tests/notification_repo_contract.py`, which both suites run.
- WS-13.12 (running) also changes `main.py`: the stores are built before the notification service. Start from its tree.

**Files:** the brief's list, plus `tests/notification_repo_contract.py`, `tests/test_mvp_150_151_repositories.py`, `tests/realinfra/notification-alert-delivery/test_mvp_150_151_repositories_pg.py`,
`tests/test_ws13_f1_crisis_guard_wiring.py` (`SETTINGS_ENV` needs the salt or every strict start fails; `test_strict_lifespan_with_everything_in_place...` pins `plane.subscribed` and the exact task names), `tests/test_if01_runtime_adoption.py` and
`tests/test_mvp_063_154_156_safety_consumer.py` (strict and real-plane starts), the producer contract test and `tests/contracts/expected_failures.yaml`.

**Real dependencies:** WS-13.12 (W1), WS-14.13 with 06.11 and 09.11, WS-09.17 (needs 09.7, W2 held patch). No W2 notification task. Store half first, wiring when 14.13 and 09.17 are in.

**Rulings to take**
1. Keep the unused links of an episode that is still **open**; delete them for acknowledged and resolved ones. The brief deletes all. Why: the token row holds no patient data (a hash of the clinician's address), and deleting it takes the acknowledge button away from the clinician who was just paged. Links expire after 24 h.
   In the real-infra test let one of the two episodes be acknowledged and one open. Cost if wrong: hashes of links stay one day longer.
2. An open episode stays open and is re-paged under the pseudonym. The roster answers 404 for the pseudonym, so the care team is empty and the on-call clinicians are paged. Do not resolve it automatically. Why: duty of care (D-24). Cost: an alert about somebody whose contact data is gone; a clinician resolves it.
3. `erase_subject` deletes `WHERE subject_user_id = $1 OR user_id = $1` (the legacy column still exists). Cost: none.
4. The salt check at start is fatal in strict, as the brief says, but place it before `_start_crisis_consumer`, so that no page is half handled.

**Traps**
- `pseudonymize_user` runs in one transaction that first takes `lock_user(tx, user_id)`, so that it does not cross a decision of the pager. Do not change `last_event_at`: it is a clock for updates.
- A page in flight during the erasure: `record_attempt` raises `LookupError`, the page stays pending and is sent once more. That is a duplicate, not a loss. Do not suppress the error.
- `RiskDigest._failed` calls `mark_risk_failed_attempt`, which raises `LookupError` when the window was just deleted. `run_periodic` logs it, but the other windows of that run are skipped. Catch it in `_failed` (declare `src/domain/monitoring.py`) or return quietly.
- `InMemoryCrisisAlertRepository` has no field for `pseudonymized_at` and `CrisisEpisode` must not get one: its field names are the SELECT list. Keep the time in a side dict.
- The erasure group must not replace the crisis group in `_start_crisis_consumer`'s readiness check. A broken erasure consumer must never stop the crisis consumer; subscribe the crisis group first.
- Do not import `EncryptionSettings` or `get_phi_codec` here: the service must not need the master key.
- `acknowledged_by` and `resolved_by` name staff and stay.

**Tests to add:** an open episode of an erased user is still re-paged and its link still works; a second event for the same turn after the erasure; the strict start without the salt fails by name; an erasure while a page is being sent.
**Hand-offs to tick:** the notification half of `handoffs.md:137`. `:138` (purge of expired link rows) has no owner; it fits here as one DELETE of rows past `expires_at` in the same method, for this user only. A general purge stays open.
**Proof:** both new files (Docker), the notification suite, `tests/realinfra/notification-alert-delivery` in its own process, `tests/integration/test_phi_encryption_activation.py`, `tests/bootstrap -k notification`, `tests/contracts`.

## WS-13.15 (ready-with-addenda)

**Stale in the brief**
- `AuditEventType.CRISIS_ALERT_*` do not exist yet: WS-09.9 adds them. `audit_runtime` comes with 09.11. The RED today is an `ImportError`, not the `AttributeError` of the brief.
- `AckResult` has no user id. For an acknowledgement by link use `episode.user_id` from the lookup already made. For the two API routes read `alerts.get(alert_id)` afterwards, guarded; without it `subject_user_id` stays None. Do not add a field to `AckResult`: the contract tests compare whole values.
- In `resolve_crisis_alert` `ALREADY_RESOLVED` also reaches the return. Audit only `RESOLVED`, and only `ACKNOWLEDGED` for the other two.

**Files:** the brief's list. `tests/test_mvp_011_064_crisis_paging.py` and `tests/test_mvp_082_repage.py` only if a case that counts time or tasks turns red.

**Real dependencies:** WS-09.9, 09.10, 09.11 (W3 phase A). WS-04.10 (audit wiring, after 04.8 of W2) only for the live effect: until then each call counts as `unconfigured` and writes nothing, so land it after 04.10. 13.14 is lane order only: the two share the suite and no source file.

**Rulings to take**
1. **The audit may not delay a page.** Await it for at most 1 s with `asyncio.wait({task}, timeout=1.0)`, keep a strong reference to the task, and go on ([integrator] `audit_runtime.bounded` from 09.11 does this). Why: in strict `audit()` retries four times and a hung pool waits much longer, while the handler has 30 s and needs about 20. Cost if wrong: an audit row can come late or be missing after a crash; the failure counter shows it.
2. Audit after `record_attempt`, in a `finally`, so that a failed record still leaves an audit row and the duplicate guard comes first. Cost: none.
3. One row per attempt that was really made: also when `claim`, `render` or `deliver_one` raises (`CRISIS_ALERT_FAILED`, `AuditOutcome.FAILURE`), but none for `already_delivered`. Updates (`crisis_update`) and the monitoring digest are not pages and get no row, as the brief says.
4. After an erasure `subject_user_id` is the pseudonym, because the episode holds it. Do not look for the old id. Cost: the trail before and after is linked only by `alert_id`.

**Traps**
- `details` keys are exactly `channel`, `role`, `level`, `attempt`. A re-page is `action="page"` with its `page_seq`; do not add `repage`: the allow-list drops it with a warning.
- Never put the recipient hash, the address or the token into the row.
- Import `audit` at module level in both modules, because the tests patch the name there. `crisis_paging.py` is imported by scripts and tests without a pool: the import must not configure anything.
- The brief's second test swallows every exception. Assert the outcome (`FAILURE`) and the role as well.
- The link route has no body in the third test; that works only while `pages_requested <= 1`.

**Tests to add:** an `audit` that hangs does not delay the second tier; an `audit` that raises does not fail the page; resolve writes `action="resolve"` once, not twice; no row for a refused or expired link.
**Hand-offs:** none. **Proof:** the new file and the notification suite; at the barrier one real page in the stack with one `audit_events` row.

---

## Work no task owns

- **WS-06.11 deletes a crisis page.** `erase_user_events` removes all outbox rows of the user except the two protocol events, also rows that are still `PENDING`. A user who writes a crisis message and deletes the account during a Kafka outage pages nobody. Proposed for 06.11: keep unpublished `safety.crisis.detected` and
  `safety.escalation.triggered` rows (and their dead letters) and delete them after they are published. Must be decided before 11.18 and 12.12 land.
- `make_user` records no consent (see 11.20): [integrator] slice 05.16a.
- **Rows that arrive after the erasure.** An event that a service handles after `user.deleted` (consumer lag, a retried page, a late memory write) stores the real user id again: a new `crisis_alerts` or `escalations` row, or a memory record. Nothing erases it. [integrator] WS-14.F3 publishes the same request again 1 h and 23 h later; every deleter is safe to run twice.
- `src/solace_infrastructure/gdpr/erasure.py` still logs `str(exc)` and puts it into the report (`handoffs.md:125`). asyncpg text can quote a value. Proposed for WS-14.13, which works in that package.
- One helper for the task registration of a late consumer group: [integrator] in WS-14.13.
- Stale `orchestrator_threads` rows (W4), a general purge of expired `crisis_alert_ack_tokens` (`handoffs.md:138`), and env-contract rows for the two new WS limits (WS-03).

# Area: therapy-diagnosis


Checked on 2026-12-23 against `fc83e0e` (branch `claude/sleepy-bell-1va8qc`) plus the held patches, by reading only: no test, no container. Read a section after its brief; where the two differ, this wins, and a ledger Ruling wins over both. Every "Ruling" is a proposal until the controller ledgers it.
`T` = `services/therapy_service`, `D` = `services/diagnosis_service`. Crisis texts are cited by index only.

## Applies to all seven

- **Commands.** Replace the PowerShell with `export PYTHONPATH="$PWD:$PWD/src" ENVIRONMENT=test TELEMETRY_ENABLED=false`, then `.venv/bin/python -m pytest <path> -o "addopts=" -p no:logging -q`. Real infra: add `SOLACE_REQUIRE_REALINFRA=1`. Checkpoint with `docs/mvp/exec-state/tools/mvp_exec.py checkpoint "<task>:head"`.
- **None of the seven needs a migration slot, AWS, a new environment variable or an owner answer.** `THERAPY_SESSION_STORE_MAX_MESSAGES` is already in `env-contract.yaml:408` and in compose.
- **Two serial lanes.** Therapy: all five tasks edit `api.py`, `main.py`, `service.py` or the Redis store. Diagnosis: 16.13 and 16.14 both edit `service.py`. The two lanes share no file and can run side by side.
- **The plan's order is lane order only.** What each task really waits for:

| Task | W2 tasks that must be in | W3 tasks that must be in |
|---|---|---|
| 15.14 | 15.9 (`_get_plan`), 15.11 (`api.py`), 11.9 (the fixed plan id) | none |
| 15.16 | 09.7, 04.8, 15.6, 15.9 | none |
| 15.13 | 15.8, 15.9, 15.10, 15.11 | 14.13 (so 06.11, 09.9, 09.11) |
| 15.15 | 15.11 (15.4 to 15.10 rewrite the same log lines) | 09.9 (`PHI_READ` and others), 09.11 (`audit_runtime`) |
| 15.23 | 15.6, 15.7, 15.11 | 07.12 |
| 16.13 | 16.7, 16.8, 16.9, 16.12 | 14.13 |
| 16.14 | 16.7, 16.8, 16.12 | 07.8, 09.9, 09.11 |

- **Best order.** Therapy: **15.14, 15.16, 15.13, 15.23, 15.15**. The first two need no W3 task, so they can start as soon as the W2 lane ends, while W3 phase A runs. 15.15 goes last because it audits the final routes and logs. Diagnosis: whichever of 16.13 (after 14.13) and 16.14 (after 07.8 and 09.11) is free first.
- 04.10 (audit wiring) is not needed to build 15.15 or 16.14. Without it `audit()` writes nothing and only counts. It must be in before the W3 barrier. 09.12 is needed only as the convention for the row format.
- **Add to `schedule_dag.json` before dispatch:** 15.13 and 16.13 after 14.13; 15.15 and 16.14 after 09.11; 16.14 after 07.8; 15.23 after 07.12 (not after 11.21). Drop the edges 15.13 to 15.14, 15.14 to 15.15, 15.15 to 15.16 and 16.13 to 16.14, and keep the mutexes. Add mutexes: 15.13 on `redis_session_repository.py`, `session_manager.py`, `context_assembler.py`; 16.13 on `domain/erasure.py` and `redis_session_repository.py`.
- **Regression for each:** the service's own suite; `tests/bootstrap/test_service_conformance.py -k <service>`; `tests/build/test_mvp_038_lint_gate.py`; `tests/build/test_import_roots.py`; `tests/contracts`; `tests/integration/test_phi_encryption_activation.py`.
- **The briefs' tests contain crisis text.** Take it from the shared set instead: `solace_clinical.phrases.load_phrase_set().positive[i].text`, with the index in the test and never the text in a test id or a report. Pick an index with `min_level` HIGH or CRITICAL and the category the test needs. For the "text never appears in a log" assertion, compare with that variable.
- **No open line of `ledger/handoffs.md` names any of the seven.** The hand-offs come from the W2 readiness notes and are listed per task.

### The erasure marker (one design for 15.13 and 16.13)

The briefs keep the tombstone in process only. That is not enough:

1. `user.deleted` reaches one worker of the group. A turn on another worker writes the session back: W2 (15.9, 16.7) re-creates a missing Redis key on purpose.
2. The IF-16 handler erases the stores first and calls `purge_caches` last. In between, a turn on the same worker can write too.
3. Both services keep a direct erase route (`DELETE /api/v1/therapy/users/{id}`, `DELETE /api/v1/diagnosis/user/{id}`). It erases one service and leaves the account alive. A permanent tombstone would lock that user out for good, so the briefs' sentence "the account is never re-created" does not cover this route.

Build this in each service's Redis store:

- `ERASED_MARKER_TTL_SECONDS = 7200`, a module constant, not a setting. It outlives an access token (30 minutes by the code default) and any running turn, and it ends the lock of case 3.
- Key: `solace:erasure-marker:<therapy|diagnosis>:<sha256 of the user id string>`. It must not start with the store prefix (the brief asserts that no `solace:therapy:*` key is left) and must not contain the user id (the real-infra test asserts that no key does).
- `delete_user_data` sets the marker **first**, then deletes. Register the Redis store **first** in `build_user_data_erasure`, so that the marker exists before any Postgres delete.
- `try_save_session`: `await pipe.watch(key, marker_key)`; if the marker exists, raise a new `SessionErased`, and do not count it as a conflict. The save and the erasure can then not interleave. The plain `save_session` of therapy gets the same check.
- `async def is_erased(user_id) -> bool`.
- In the service: a local `OrderedDict[UUID, deadline]` (monotonic clock, same 2 h, at most 10 000 entries), checked before Redis. Record it first, then clear the caches.
- Postgres (`end_session`, plan save): check before the write **and again after it**. If the second check finds the marker, delete the user's rows again (`delete_user_data` under `acting_as_user`) and the outbox rows (`solace_events.service_plane.erase_user_events`, from 06.11), then answer "not found". The marker is set before the Postgres delete, so every order of events ends clean. If Redis is down at the second check, keep the row and log it: the erasure cannot complete without Redis either, and its retry deletes the row.
- A running turn can fill the process caches again after the purge. At the end of `process_message` / `assess`, when the user is erased, purge again and return "not found".
- **The crisis screen and its publish still run first,** before the marker check. An erased user who writes a crisis message in the last minutes of a token still gets a page and the resources.

Rulings that go with it:
1. The marker lives 2 h, in Redis and in process - it must cover running turns and live tokens, and must not lock a living account - cost if wrong: one constant.
2. Copies in the memory of another worker are dropped when that worker meets the marker, or when its LRU or a restart removes them; there is no broadcast. The Dockerfiles start one worker per container - cost if wrong: PHI stays in one process's memory until its restart.
3. A crisis is published for an erased user too - safety comes before the clean-up - cost if wrong: one event row with a user id, removed by the 7-day purge.

## WS-15.13 (ready-with-addenda)

**Stale in the brief, and the correction**
- The tombstone: use the marker above.
- **`test_mvp_198_erasure_consumer_is_registered` cannot pass as written, for two reasons.** Under `ENVIRONMENT=test` `create_unit_of_work` returns the in-memory repositories, which have no `delete_user_data`, so `user_data_erasure` is `None` and nothing is registered. And `plane = object()` has no `publish`, which `main.py` reads after 15.5. Correction: patch `services.therapy_service.src.infrastructure.repository.create_unit_of_work` (`main.py` imports it inside the function, so patching the module works; `test_mvp_095_runtime_session_store.py:67` does the same) to return a `UnitOfWork` whose three repositories have `delete_user_data`, and use `SimpleNamespace(publish=<async fake>)` as the plane. `register_user_erasure_consumer` must be a module-level import in `main.py`.
- **The memory-context cache is in the text but its file is not declared.** `ContextAssembler.clear_cache(user_id)` exists today (`context_assembler.py:352`). 15.10 rewrites the cache with a hashed message in the key; if that removed the user id from the key, add a user index. Therapy tests pass doubles without `clear_cache`, so guard the call.
- **`SessionManager` has no way to drop a user.** The test needs `get_user_session_count(uid) == 0`. Add `purge_user(user_id) -> int` (sessions and `_user_session_counts`).
- `purge_user_caches` must be `async` (IF-16 awaits it).
- `ProgressTracker.purge_user` clears `_scores` **and** `_metrics`. `HomeworkManager.purge_user` clears `_assignments` and `_user_assignments`. `TreatmentPlanner.purge_user` clears `_plans`: their ids are the planner's own, not the DTO's, so filter by `user_id`.
- `EventBus.get_published_events` returns `.copy()`; with a deque return `list(...)`. `EventStore` is used by nobody; leave it.
- After 15.8 the repositories take `(codec)`, and the key of `outcome_measures` is `id`. Use the fixtures that 15.8 left in `tests/realinfra/therapy-service`. There is no `app_pool` fixture; `phi_codec` calls `reset_phi_codec()` before and after; async fixtures need `loop_scope="session"`.
- Registration order: `therapy_redis`, `therapy_sessions`, `treatment_plans`, `outcome_measures`. The foreign key of `therapy_sessions` to `treatment_plans` is ON DELETE CASCADE, so the brief is right about the count. `homework_assignments` and `therapy_interventions` go by cascade; no code writes them.
- `erase_user_data` already sets and restores the RLS user by hand; the change to `acting_as_user` is a tidy-up.
- [integrator] **The producer check of `user.erasure.completed` is missing from the brief.** WS-05.14 expects it in this service's suite. Add one test (`verify_event_producer` on `tests/contracts/events/therapy__user/user.erasure.completed.json`, driven as in the memory section of `memory-personality-analytics.md`) and remove only your own entry from `tests/contracts/expected_failures.yaml`. If 05.14 has not landed, leave both to it.
- [integrator] After the registration call WS-14.13's `watch_late_consumer(runtime, erasure_group_id("therapy-service"))`; otherwise `/live` does not see a dead erasure consumer. A test double for the plane then needs `long_running_tasks()`.

**Files to declare (beyond the brief):** `T/src/infrastructure/redis_session_repository.py`, `T/src/domain/session_manager.py`, `T/src/infrastructure/context_assembler.py`, and one new test file for the marker (for example `T/tests/test_mvp_198_erasure_across_workers.py`).
**Pinned tests:** `test_gdpr_erasure.py` compares sets and dicts, not the order, so nothing in it breaks; add one order assertion there. Its `_FakeUserRepo` stands in for the Redis store, so the marker must be set inside the store and not in `gdpr.py`. `test_events.py::test_get_published_events` stays green with a list.
**Real dependencies:** WS-14.13 (hard: import), and with it 06.11, 09.9, 09.11. In W2: 15.8, 15.9, 15.10, 15.11. 05.2 and 06.8 are done.
**Buildable before 14.13:** everything except the three lines in `main.py` and their test.
**Rulings**
1. The marker rulings above.
2. The consumer is registered in `build_therapy_components`, after the orchestrator exists. Strict without a plane or without erasure already refuses to start, so there is no new branch - cost if wrong: none.
**Tests to add**
1. Two orchestrators on one fakeredis: B holds the session in its cache, A erases, B's next message answers `SESSION_NOT_FOUND`, and no `solace:therapy:*` key comes back.
2. The erasure runs while a turn waits in a slow assembler: nothing is left in Redis or in any process store.
3. `end_session` that saves to Postgres while the erasure runs leaves no row (real Postgres and Redis).
4. When the marker has expired, a living account can start a session again.
5. A crisis message from an erased user still publishes once.
**Hand-off addressed to it:** `W2-order.md` line 165 and the 15.9 section (cross-worker write-back): done by the marker.
**Hand-off to write:** WS-14.13: `UserDataErasure.erase` logs `error=str(exc)` and keeps it in `report.failed`; a database error can quote a row. Log the type.
**Proof (Docker):** both files of the brief, the new file, `tests/realinfra/therapy-service`, therapy suite, `tests/bootstrap`.

## WS-15.14 (ready-with-addenda)

**Stale in the brief, and the correction**
- **The brief contradicts its own test, and its text would lose every user's plan.** It says that an unknown id gets a new `uuid4()`. But WS-11.9 always sends the same id per user (`uuid5` of the user id) and keeps no other. The first start would save the plan under a random id; after a restart the `uuid5` is unknown again, so each restart makes a new, empty plan. The brief's test also expects `plan_id` to be kept on the first start of a new id. Rule to build, in this order:
  1. `_get_plan(requested_id, user_id)` returns a plan: use it.
  2. The cache holds that id for another user, or the insert is refused (step 4): the id is taken. Use the caller's newest active plan (`unit_of_work.treatment_plans.get_active_by_user`), else create one under `uuid4()`.
  3. Otherwise the id is free: create the plan under the requested id.
  4. A foreign row in Postgres is invisible under RLS, so step 1 reads it as unknown, and the save then hits the primary key. With `ON CONFLICT ... DO UPDATE` Postgres raises `InsufficientPrivilegeError`. Catch exactly that and `UniqueViolationError` around this one save, then go to step 2. Any other error still fails the start (15.9 ruling 2).
- `process_message` reads the plan through `session.treatment_plan_id`, so bind the session to the real id before `create_session`, and put the real id into `SessionStartedEvent` too.
- After 15.9 `_treatment_plans` is an LRU. Do not write B's plan over A's entry: that is what happens in the cache today when only `_get_plan` refuses.
- `test_mvp_193_own_plan_id_is_reused` fails first only because the result has no such field; the behaviour is right today. It is a guard, so count the foreign-id case as the RED.
- "Documented for WS-11": there is no document to change. The response already has the field, and `session_start.json` does not fix its value to the request. Check WS-11.9 as landed: it must store the id of the **response** in `active_treatment`, not its own `PLAN`. If it does not, write the hand-off; do not edit the agent here.

**Files to declare (beyond the brief):** `T/tests/test_mvp_190_durable_plans_and_risk.py` only if a case there breaks, and one real-Postgres case in `tests/realinfra/therapy-service/` (new file `test_mvp_193_plan_ownership_pg.py`), because fakes cannot show step 4. So this task needs Docker, although the brief says no.
**Pinned tests:** `test_service.py` reads `_treatment_plans`; the 15.11 contract test starts a session with the contract's id and must stay green.
**Real dependencies:** 15.9 and 15.11 (W2), 11.9 (for the id rule). Not 15.13.
**Rulings**
1. An unknown id is kept when it is free - it makes the orchestrator's fixed id durable, and the brief's test wants it - cost if wrong: a caller chooses the id of their own plan.
2. A taken id falls back to the caller's own newest plan before a new one is made - the `uuid5` can be computed by anyone who knows the user id, so somebody could occupy it, and without the fallback the owner would lose their plan at each start - cost if wrong: one more query on a rare path.
3. A taken id is no error to the caller and is logged as `treatment_plan_id_taken` with the caller's session id only - a 403 would confirm that the id exists.
**Hand-offs:** 15.9 left the binding across users to this task; done here.
**Proof (Docker for the one case):** new files, therapy suite, `tests/contracts`, `tests/realinfra/therapy-service`.

## WS-15.15 (ready-with-addenda)

**Stale in the brief, and the correction**
- `solace_security.audit_runtime` and the `PHI_*` members of `AuditEventType` do not exist. They come from WS-09.11 and WS-09.9. Import `audit` by name at the top of `api.py`: the test patches `services.therapy_service.src.api.audit`.
- The crisis and alert log lines the brief lists (`service.py:430`, `safety_alerts_triggered` in `api.py`) are rewritten by 15.4 to 15.6, and 15.11 removes the `str(e)` calls of `api.py`. Do this task on the final W2 code; expect less to change and a different RED.
- **PHI log lines the brief misses** (line numbers of today):
  - `technique_selector.py:102` logs the diagnosis: drop it. `:127` logs the user id with the technique name: drop the user id.
  - `homework.py:263` logs the free-text title of a custom homework: drop it. `:234` logs the user id with the template name: drop the user id.
  - `progress.py:225`, `:316` and `:363` log the user id with a score, a severity or a change: drop the user id.
  - `str(e)`: `service.py` 395 and 775 (hand-off from the W2 therapy notes), 284 and 490 if they are still there, `events.py:280`. Log `error_type=type(e).__name__`.
  - Any `context_assembler.py` call that logs `str(e)` and survived 15.10.
- **Routes the brief misses:** `DELETE /sessions/{session_id}` is `PHI_DELETE`. `/techniques` and `/status` hold no PHI.
- **An audit write must never delay a crisis reply.** The brief audits before the domain call. In strict, `audit()` tries four times and can wait for a database connection each time; `/message` has 8 s in the orchestrator. Correction for every route: run the domain call first, then audit; start `audit()` as its own task with a strong reference and wait at most 1 s for it (`asyncio.wait({task}, timeout=1.0)`, no cancel, so that a slow write still lands; [integrator] `audit_runtime.bounded` from 09.11 does this). Write the row when the domain call failed too, with `AuditOutcome.FAILURE`.
- Row format as in WS-09.12: for an on-behalf-of call `actor_type="service"`, `actor_id=current_user.via_service` and `details={"via_service": ...}`; else `actor_type="user"`. `details` accepts only the keys in `ALLOWED_DETAIL_KEYS`; use `route`, `method` and `status_code`, nothing about the message.

**Files to declare (beyond the brief):** `T/src/domain/technique_selector.py`, `T/src/domain/homework.py`, `T/src/domain/progress.py`, `T/src/events.py`, `T/src/infrastructure/context_assembler.py` (only if a line is left).
**Pinned tests:** none assert log fields.
**Real dependencies:** 09.9, 09.11, 15.11. Not 09.12, 04.10 or 15.14.
**Buildable before 09.11:** the whole log half with its test. Land it as a first commit if 09.11 is late, and keep the task open.
**Rulings**
1. A refused request (403 on another user's session, plan, progress or erase) writes one row with `AuditOutcome.DENIED` - it is the access attempt that an auditor looks for, and WS-09.12 does the same - cost if wrong: extra rows.
2. The row is written after the domain call and waits at most 1 s - a reply to a person in crisis must not wait for the audit table - cost if wrong: a crash in that second loses one row; `audit()` counts its own failures.
3. `crisis_event_publish_failed` keeps the user id (ruling of 15.5: an operator must act on it) but carries no level and no category.
4. The admin path of `DELETE /users/{id}` stays: D-21 forbids admins to read, and `test_endpoint_admin_can_erase_other_user` pins it. It is audited - cost if wrong: one line to remove.
**Tests to add:** `/message` answers within 2 s while `audit` hangs for 30 s; one DENIED row for a foreign session; one PHI_DELETE row for the session delete; the log test also drives `ProgressTracker.record_score`, `create_custom_homework` and a selection without candidates.
**Trap:** the brief's `CLINICAL_KEYS` test forbids the key `safety_flags` in every log entry. Counts need another key, such as `flag_count`.
**Hand-offs addressed to it:** `W2-order.md` line 167 and the last line of the W2 therapy notes: both are in the list above.
**Proof:** new file, therapy suite, `tests/contracts`. WS-05.15 uses the rows later.

## WS-15.16 (ready-with-addenda)

**Stale in the brief, and the correction**
- Copy the shape of WS-16.9 as landed (`D/src/infrastructure/redis_session_repository.py`): same envelope, same settings, same error handling. Do not invent a second one.
- **Strictness.** The store sees only the bare `ENVIRONMENT`. In `main.py`, after the Redis check, raise `StartupDependencyError("phi_codec", ...)` when `strict and runtime.phi_codec is None`. Keep a `RuntimeError` in the store as a second lock. Order matters: a strict case in `test_mvp_095_runtime_session_store.py` expects the Redis error first.
- **The brief's fixture leaks.** `get_phi_codec()` is a process singleton, so call `reset_phi_codec()` before and after, or build `PHICodec(...)` directly as the 16.9 test does.
- Signatures from `pending/WS-09.7.patch`: `encrypt(value, *, field, owner_id)`, `decrypt(value, *, field, owner_id)`; `PHIDecryptError` and `PHIConfigError` are **not** `ValueError`.
- **A blob that cannot be decrypted must never become a 500.** 15.6 bounds the read and falls back to the cached session with `session_store_unavailable`; check that its `except` covers `PHIDecryptError`. If the envelope is readable and `enc` is not, the CAS merge cannot read the committed copy: raise a named store error and let the crisis path answer with `session_persist_failed`. Never overwrite blindly, because that could drop a higher risk level.
- Readers of the raw blob to change: `get_session`, `get_active_sessions`, `try_save_session` (the version) and `delete_session` (`user_id`, from the envelope).
- The cap limits only what is stored. The copy in memory keeps growing during a session; trim it to the same number where `process_message` persists. No phase rule counts beyond 10 messages (`validate_transition`, `_maybe_transition_phase`), so 50 changes no behaviour.

**Files to declare (beyond the brief):** `T/src/domain/service.py` (the trim, and the `except` if 15.6 left a gap).
**Pinned tests:** `test_redis_session_repository.py`, `test_session_durability_wiring.py` and `test_mvp_095_runtime_session_store.py` build the store without a codec under `ENVIRONMENT=test`. They stay green with ruling 1. The strict cases there and in the bootstrap tests need a `phi_codec` in `fake_runtime`.
**Real dependencies:** 09.7, 04.8, 15.6, 15.9. Not 15.15 and not 15.13. If 15.13 is in already, keep its marker check inside the WATCH.
**Rulings**
1. Without a codec outside strict the store writes plaintext and warns once - dev must boot with the compose defaults, and 16.9 rules the same - cost if wrong: synthetic plaintext in a dev Redis.
2. In strict a plaintext blob counts as unreadable - sessions live 24 h at most and no strict database exists - cost if wrong: one lost live session at the first deploy.
**Tests to add:** a wrong key: the crisis reply still lists the resources; a wrong owner id in the envelope does not decrypt; two workers with a CAS conflict still merge flags and risk through the encryption; strict without a codec refuses to start.
**Trap:** only `user_id` and `version` may stay in clear.
**Proof:** new file, therapy suite, `tests/bootstrap/test_service_conformance.py -k therapy`, `test_phi_encryption_activation.py`. No Docker (fakeredis).

## WS-15.23 (ready-with-addenda)

**Stale in the brief, and the correction**
- `AuthenticatedUser.locale` does not exist until **WS-07.12**. Before that the model silently ignores the argument, and `current_user.locale` raises.
- **WS-11.21 is not needed to build this.** Therapy ignores an unknown body key today, so either order works; whichever lands second runs `tests/contracts` again.
- `resolve_locale`, `crisis_resources` and the fallback behave as the brief says. Only `en-US` is populated, so `fr-FR` gives the generic fallback without a US number.
- **The failure body needs the locale too.** 15.11 puts `resources` into `detail` when a HIGH or CRITICAL turn fails (for example 404). Use the same `message_locale(...)` there, or a user in another country gets US numbers exactly when the session is lost.
- **The LLM prompt names the US line** (hand-off from the 15.7 section). `get_therapy_prompt(modality, is_crisis)` returns the shared `therapy_crisis` text with the US number, and it is used on calm turns while the session risk is still HIGH. Add `resources: list[dict] | None = None`: when given, replace the bracketed US line with the resources of the resolved locale and add "name no other phone number". Without the argument the text stays as it is, because `test_llm_client.py` (line 424 and 488) checks it. Do not edit `services/shared/infrastructure/llm_client.py`.
- `domain/interventions.py:284` also holds the US number, but no composition uses that class. Leave it and say so in the report.

**Files to declare (beyond the brief):** `T/src/infrastructure/__init__.py` (the prompt) and `T/src/domain/service.py` (pass the resolved resources to `_generate_response`).
**Pinned tests:** none break. The brief's cross-country cases stay as written.
**Real dependencies:** 07.12, 15.6, 15.7, 15.11. 12.2 and 07.2 are done.
**Rulings**
1. Any on-behalf-of caller (`via_service` set) is trusted for the body locale - only services with a signed service token can be one, and D-29 says that the orchestrator relays the claim - cost if wrong: compare with `orchestrator-service`.
2. A body locale of more than 35 characters is refused with 422 before the crisis screen, as the brief's test pins. The orchestrator sends only resolved tags of at most 6 characters - cost if wrong: a direct caller with a broken client gets no screen; the pilot has no direct callers.
3. A relayed call without a locale means en-US (D-29).
**Tests to add:** a 404 on a crisis message with relayed `fr-FR` carries no US number in `detail.resources`; the LLM of a session with HIGH risk and `fr-FR` receives a system prompt without a US number; no log entry of `/message` contains the locale.
**Trap:** `create_application()` runs the real middleware; the test needs no `Authorization` header because `get_current_user` is overridden, and `forwarded_auth_headers` then sends none.
**Proof:** new file, `test_llm_client.py`, `test_mvp_201_crisis_reply_integrity.py`, therapy suite, `tests/contracts`.

## WS-16.13 (ready-with-addenda)

**Stale in the brief, and the correction**
- The tombstone: use the marker above. The brief's test (a start after the erase raises `DiagnosisSessionNotFound`) passes with it.
- **The delete order in Postgres is already changed by 16.8** (records first, then sessions, in one transaction). Here only add `diagnosis_hypotheses` and `diagnosis_symptoms` before the sessions. Both tables exist (001) and have `user_id` and FORCE RLS (009); no code writes them. The brief's RED "`diagnosis_postgres == 1`" will not appear any more; the RED of the real-infra test is the marker and the write-back case.
- `build_user_data_erasure` lives in `D/src/domain/erasure.py`, not in `infrastructure/`. Register `diagnosis_redis_session` first and `diagnosis_postgres` second. With no session store the registry holds only Postgres, as `test_gdpr_erasure_wiring.py` pins.
- `EventDispatcher`: with `deque(maxlen=1000)` remove `_max_log_size` and the slice in `dispatch` (a deque cannot be sliced). `get_event_log` already builds a list. The log holds hypothesis names, so the purge matters.
- **`delete_user_data` skips Redis when there is no repository** (`if self._repository:`), and the route still answers 204. Build the erasure when either store exists, and raise when neither does. `build_user_data_erasure` then needs an optional repository.
- `extract_symptoms` keeps no session today. Its marker check goes after the crisis screen and publish of 16.5.
- `start_session` raises `DiagnosisSessionNotFound` for an erased user, but the route `/session/start` maps nothing. Map it to 404 `SESSION_NOT_FOUND`; without that it is a 500 and the orchestrator retries it. WS-11.10 restarts a session once on 404; its restart then fails with 404 again and ends as degraded. Check that it does not loop.
- `delete_user_data` answers `None`, and the route 204: keep both.
- [integrator] **The producer check of `user.erasure.completed` is missing from the brief.** WS-05.14 expects it in this service's suite. Add one test (`verify_event_producer` on `tests/contracts/events/diagnosis__user/user.erasure.completed.json`, driven as in the memory section of `memory-personality-analytics.md`) and remove only your own entry from `tests/contracts/expected_failures.yaml`. If 05.14 has not landed, leave both to it.
- [integrator] After the registration call WS-14.13's `watch_late_consumer(runtime, erasure_group_id("diagnosis-service"))`; otherwise `/live` does not see a dead erasure consumer. A test double for the plane then needs `long_running_tasks()`.
- `assess` can run up to 6 s while the erasure runs. Check the marker again before `_update_session` and before the persist.

**Files to declare (beyond the brief):** `D/src/domain/erasure.py`, `D/src/infrastructure/redis_session_repository.py`, `D/src/api.py` (the 404 of `/session/start`), one new test file for the marker.
**Pinned tests:** `test_gdpr_erasure_wiring.py` (the in-memory count stays 3) and `test_session_durability.py:172` (membership only) stay green; `test_batch_5_3.py::test_event_log` too.
**Real dependencies:** 14.13 (hard: import), and with it 06.11, 09.9, 09.11. In W2: 16.7, 16.8, 16.9; 16.12 by lane.
**Buildable before 14.13:** all but the registration in `main.py`.
**Rulings:** the marker rulings above. In addition: the direct delete route keeps erasing only this service - WS-14.16 owns account deletion - cost if wrong: a user who calls it directly keeps their other data.
**Tests to add:** the first four of 15.13, for this service: a session cached on a second worker; an erasure while `assess` waits in a slow extractor; `end_session` during the erasure leaves no row and no `diagnosis.completed` outbox row (real Postgres); a living account can start again after the marker has expired. And a crisis message of an erased user still publishes once.
**Trap:** in the registration test the store check needs `pg_pool` not `None`; `object()` is enough because nothing queries it.
**Hand-offs addressed to it:** `W2-order.md` line 165, the 16.7 section, and "Work no task owns" of the W2 diagnosis notes: the marker answers all three.
**Proof (Docker):** both files of the brief, the new file, `tests/realinfra/diagnosis-service`, `D/tests`, `tests/integration/test_diagnosis_vignette.py`.

## WS-16.14 (ready-with-addenda)

**Stale in the brief, and the correction**
- `authorize_subject`, `audit_runtime` and the `PHI_*` types do not exist yet (07.8, 09.11, 09.9).
- **Do not use `authorize_subject` for `DELETE /user/{user_id}`.** It lets an assigned clinician through, who could then delete a patient's record. Today the route allows the user and admins. Correction: only the user themself (`str(user_id) == current_user.user_id`), everybody else gets 403 `SUBJECT_FORBIDDEN`. An erasure by an admin goes through user-service and the event.
- **`/session/{id}/state` and `/challenge/{id}` know the owner only after a lookup.** Call `get_session_state(session_id, user_id=None)` (the form 16.7 leaves), authorize against its `user_id`, and only then answer. For `/challenge` pass the owner id to `challenge_hypothesis`, not the caller's id, or an assigned clinician gets 403. The service call runs before `authorize_subject`, but it reads only cache and Redis and nothing is returned before the check.
- **The brief understates the test changes.** `_mock_user` in `test_api_integration.py` is a clinician, and 17 cases post a random `uuid4()` as the user. 16 of them become 403; `test_invalid_phase_value` stays 422. Change `_mock_user` to `roles=["user"]` and use `TEST_USER_ID` in every case. That also undoes the owner override 16.7 added for `test_challenge_hypothesis`. The cases for an invalid UUID and a missing field do not change.
- Four log lines the brief names are rewritten by 16.3 to 16.8 (`diagnosis_update_unknown_session`, `assessment_timeout`, `risk_indicator_detected`, `session_ended`). Work from the final W2 code.
- **PHI log lines the brief misses:** `advocate.py:222` (`hypothesis_challenged`) and `evidence.py:164` log the hypothesis name; `differential.py:489` and `:492` log `str(e)`, and so do `symptom_extractor.py:457` and `:460` if 16.4 left them, `events.py` `handler_error`, and `service.py` `session_record_persist_failed` and `history_repo_load_failed`. Log the type only, and `hypothesis_id` or a count in place of the name. The brief's test does not catch the first two: the difference between "Depress" in a name and in the message only shows when the differential generator is wired, so wire it in that test.
- Audit: the same helper rules as in 15.15. On `/assess` and `/extract-symptoms` run the domain call first and wait at most 1 s for the row. Authorization stays **before** the domain call.
- For a user's own request `authorize_subject` makes no query, so no crisis turn waits for the assignment table. A failed lookup for a clinician must refuse the request (503 or 500), never let it through.

**Files to declare (beyond the brief):** `D/tests/test_api_integration.py`, `D/src/domain/advocate.py`, `D/src/domain/evidence.py`, `D/src/domain/differential.py`, `D/src/events.py`.
**Pinned tests:** `test_api_integration.py` as above. `test_session_idor.py` tests the domain only and stays green. The provider contract `assess_user_mismatch.json` still gets `USER_ID_MISMATCH`: there the body names the caller, and the session belongs to somebody else.
**Real dependencies:** 07.8, 09.9, 09.11 (W3 phase A); 16.7, 16.8, 16.12 (W2). Not 16.13, 09.12 or 04.10.
**Buildable before phase A:** the log half with its test, the delete rule, and the clean-up of `test_api_integration.py` to the caller's own id (it is green today as well).
**Rulings**
1. Only the user can delete through this route - D-21 gives admins no path to diagnosis data, and an assignment is for care, not for deletion - cost if wrong: one condition.
2. A refused subject writes one row with `DENIED`, with the wanted subject id - as in 15.15.
3. `authorize_subject` runs before the crisis screen - for self it is immediate, and an unassigned clinician's text says nothing about the patient - cost if wrong: none known.
4. Therapists get no access: 07.8 names only the role `clinician`.
**Tests to add:** an assigned clinician reads state and history (200), and the RLS user inside the call is the patient (record `get_current_user_id()` in a fake repository); an assigned clinician and an admin both get 403 on delete; a checker that raises gives no 200; `/assess` answers within 2 s while `audit` hangs; one DENIED row.
**Traps:** the log test forbids the keys `safety_flags`, `categories`, `risk_type`, `primary` and `diagnosis` in every entry, so use `flag_count`. `session_state_requested` logs the caller's id with a session id: that is allowed. WS-16.12's status test needs `service:read:diagnosis`; do not undo that fixture.
**Hand-offs addressed to it:** 16.7 section, "WS-16.14 decides the final scope (D-21)": done here.
**Proof:** new file, `D/tests`, `tests/contracts`, `tests/integration/test_diagnosis_vignette.py`. No Docker.

## Work no task owns

- `UserDataErasure.erase` logs and returns `str(exc)` of a failed store (`src/solace_infrastructure/gdpr/erasure.py`). WS-14.13 is the natural owner, but its brief does not list the file.
- WS-11.9 and WS-11.10 on a user who was just erased: 404, one restart, 404 again. One case in each agent test should show that the turn ends as degraded and still carries the crisis reply. Suggested owner: WS-11.18, which erases the threads.
- WS-11.9 must store the plan id of therapy's response, not the id it sent (see 15.14). Check at its landing.
- Therapy has no clinician route at all; D-21 names WS-15 but no task adds one. Nothing is open to clinicians, so it fails closed. Record it as a known limit of the pilot.
- No real-stack test covers a turn that is running during an account deletion. Suggested: one case in WS-05.15.

# Area: memory-personality-analytics


Checked against `fc83e0e` by a read-only scout, on 2026-12-23. Read each section after its brief. Where it corrects the brief against the code, it wins; a recorded Ruling in `ledger/progress.md` wins over both. Every "Ruling" below is a proposal until the controller ledgers it. I ran no test. I ran one small script against `BM25Index` (results in 17.10); everything else is from reading. W2 is not finished: what a W2 task will change is taken from its brief and from `briefs/W2-readiness.md`, so check the named W2 task's report before you start.

## Order and shared files

- **Memory lane (serial, all share `domain/service.py` or `api.py`).** The plan's chain 17.10, 17.11, 17.12, 17.13, 17.14 is lane order only. The real waits on other areas differ:

  | Task | Waits outside the lane for |
  |---|---|
  | 17.10, 17.13 | nothing in W3 |
  | 17.12 | WS-07.8 |
  | 17.11 | WS-14.13 (itself after WS-06.11 and WS-09.9, 09.10, 09.11) |
  | 17.14 | WS-09.12, and 17.12 in this lane |

  Ruling: run 17.10, 17.13, 17.12, 17.11, 17.14, and swap 17.12 and 17.11 if WS-14.13 lands first. No symbol of one is used by the next, except 17.14, which needs the subject that 17.12 sets. Cost if wrong: one merge in `service.py`.
- **Memory lane starts after WS-17.9 (W2)**, because 17.5, 17.6, 17.7 and 17.9 rewrite the same functions. All line numbers in the briefs are stale after that; go by function name.
- **Personality:** 18.12 alone, after 18.8. **Analytics lane:** 18.13, 18.14, after 18.11. One builder can do both; land them as two commits.
- The three lanes share no source file. The two real-infra files are in different directories.
- No held patch in `pending/` touches these three services. `WS-09.7.patch` and `WS-09.8.patch` (codec) land before WS-04.8, and so before W2's 17.5 and 18.4.
- WS-17.4 is running now in worktree `ws174`. It adds `_authorize(current_user, subject_user_id, *, staff_roles)`, `_STAFF_ROLES`, the fixtures `memory_service_inmem` and `memory_api(user_id, roles=None)`, and `tests/test_mvp_059_api_ownership.py`. The four memory briefs use these fixtures correctly.

## Rules for every task here

- **Commands.** The PowerShell lines are stale. Use:
  ```bash
  export PYTHONPATH="$PWD:$PWD/src" ENVIRONMENT=test TELEMETRY_ENABLED=false
  .venv/bin/python -m pytest <path> -o "addopts=" -p no:logging -q
  ```
  Add `SOLACE_REQUIRE_REALINFRA=1` for real infra, one process for each `tests/realinfra/<dir>`. Checkpoint with `.venv/bin/python docs/mvp/exec-state/tools/mvp_exec.py checkpoint "<task>:head"`.
- `StartupDependencyError` takes `(component, reason)`. Strict means `is_strict_environment(SETTINGS.environment) or is_strict_environment()`.
- Never log or return `str(exc)`; log `error_type`. `logger.exception` prints the text too.
- **Producer verification of `user.erasure.completed` (17.11 and 18.12). No brief says it.** WS-05.14 writes `tests/contracts/events/memory__user/user.erasure.completed.json` and `personality__user/...`, with an entry in `tests/contracts/expected_failures.yaml` (`target_wave: 3`), and expects "each PHI service" to add the check. The coverage guard looks in the service's suite for one test file that has both `verify_event_producer(` and `memory__` (or `personality__`). So: register on a fake plane that records the handler and the published events, patch `solace_infrastructure.gdpr.consumer.erase_user_events` and `solace_security.audit_runtime.audit`, call the handler with a `UserDeletedKafkaEvent`, and assert `verify_event_producer(contract, event) == []` (it returns a list of errors). In the same change, remove only your own entry from the manifest. If WS-05.14 has not landed, do it as a follow-up commit. An entry that passes while still listed fails as `XPASS(strict)`.
- **One process.** The erasure consumer group has one member per service, so only one process gets `user.deleted`. In-process copies (memory tiers, personality `ProfileStore`) in a second worker or replica stay until it restarts. Compose runs one process of each today. Do not add workers. Say so in both reports.

## WS-17.10 (ready-with-addenda)

**Checked:** the four defects are in today's code (`service.py:675-705`, `main.py:97, 124`). No test passes `search_engine=`. `HybridSearchEngine` stays: `test_infrastructure.py` tests the class.

**Stale or wrong in the brief**
- **`test_mvp_278` cannot pass if you rank by score.** With the real `BM25Index`, "attacks of panic at night" scores 0.3869 and "panic attacks in meetings and panic at home" scores 0.3849 (shorter text wins). The brief expects the second first. It passes only through the sort at the end of `retrieve_memories`, which is by importance and time and throws the ranking away. Replace the three texts with, stored in this order: "panic attacks and more panic attacks" (0.492), "attacks of panic at night" (0.364), "synthetic grocery list" (no score). Expect the first two in that order. The best match is then also the oldest, so recency cannot pass the test.
- **The final sort must go when `query` is set.** `retrieve_memories` ends with `sorted(..., key=(importance_score, created_at))[:limit]`. With a query keep the order of `_semantic_filter` and only cut to `limit`. Without a query keep today's sort.
- **`k1` and `b` do nothing today.** `BM25Index._rebuild_index` calls `bm25s.BM25()` without them. Pass `k1=self.k1, b=self.b`.
- `_semantic_filter` lines are 675-705; `build_memory_service` also imports `HybridSearchSettings`: drop both.

**Files to declare:** as in the brief. `test_infrastructure.py` stays unedited. After WS-17.6, no other test should need an edit; if one pinned "filter, keep the recency order" with a query, change that assertion and say so.

**Real dependencies:** WS-17.6 (it rewrites `retrieve_memories` and fetches `max(limit * 5, 100)` candidates). 17.7 and 17.9 only share the file.

**Must do**
- A corpus with no token at all (texts of punctuation or empty) makes `bm25s` raise `ValueError: max() iterable argument is empty`, outside the `try`. I ran it. `rank_bm25` must skip documents without tokens, and return `[]` for an empty corpus or an empty query. Add the case: query "!!!" and records "...", expect no exception and the substring fallback.
- Default tiers include tier 2 and tier 3, which hold the same record twice. Rank by `record_id` and return each record once. Add a test with `tiers=None`.
- `index()` and `retrieve()` print progress bars. Pass `show_progress=False` to both; the index is now built on each request.
- `hybrid_search.py:125` logs `error=str(e)`: change to `error_type`.
- BM25 has no stemming ("sleep" does not match "sleeping"), and the substring fallback runs only when the ranking is empty. That is what the brief asks. Note it for WS-17.16, do not extend it.

**Rulings to take**
- With a query, relevance decides and importance does not - otherwise every safety-critical record (importance 1.0) comes first for every query; the crisis history has its own section (17.9) - cost if wrong: one sort key.

**Hand-offs:** none open. **Proof:** the new file, `services/memory_service/tests`, `tests/integration/test_session_lifecycle.py`, `tests/realinfra/memory-service` (17.6's read tests go through this function).

## WS-17.11 (ready-with-addenda)

**Stale or wrong in the brief**
- **WS-17.5 already repairs `delete_user_data`** (W2 readiness ruling: no DELETE on `user_facts`, one on `memory_user_profiles`, 4-tuple kept). So the real-infra RED is no longer `UndefinedTableError`. Check 17.5's report. If it is done, only remove the `user_facts` Table object here (first check that nothing imports it after 17.6), and take the RED from the unit file and from the wiring.
- **A pinned test breaks and is not declared.** `test_ws04_f2_weaviate_client_strict.py::test_a_weaviate_error_degrades_to_keyword_search_outside_strict` asserts `service._weaviate_repo is None`. The brief keeps the repository registered. Change that one line to `is not None` and add that an erase then fails with `ErasureIncomplete`. The other cases in that file stay: a missing `weaviate-client` package outside strict is logged, not raised, and in strict the message `weaviate-client package required in staging and production` stays.
- **The real-infra test fails as written.** `build_memory_service` does not ping Redis; the lifespan does. Without `await service._redis.initialize()` nothing is cached, and the last-but-one assertion (`other` still has keys) is false. Add that call.
- The same test calls `store_session_summary` without `session_date`, which is NOT NULL. Pass one.
- The Redis guard is `if not self._initialized: return 0`. Use `if self._client is None: raise RuntimeError(...)`. A client that is set but was never pinged must be used, not skipped.
- The consumer calls `erase`, then `erase_user_events`, then `purge_caches`. So in-process state goes **last**, and a turn that runs in between writes the user's last 20 messages from tier 2 back to Redis, after Redis was erased.
- "`plane is not None`": the runtime already refuses a strict boot without a plane.

**Files to declare** (beyond the brief)
- `services/memory_service/tests/test_ws04_f2_weaviate_client_strict.py`
- `services/memory_service/tests/test_mvp_062_erasure_contract.py` (new, producer verification) and `tests/contracts/expected_failures.yaml` (the memory entry only)
- `tests/realinfra/memory-service/conftest.py` only if a fixture is missing.

**Real dependencies:** WS-14.13 (only `register_memory_erasure`, its test and the contract test need it), WS-17.3, WS-17.5. Plan edge WS-17.10: lane only. Everything else can be built and reviewed before 14.13.

**Must do**
- `build_erasure()`: each deleter first runs `await self.purge_user_state(user_id)` (it is idempotent), then its store. Pass it as an optional argument to `build_user_data_erasure`; `test_gdpr_erasure.py` calls that function without it. The three store names do not change.
- Test the race: a store deleter that waits, and an `add_message` for the same user during the wait. After the erase and the purge, the process holds nothing, and Redis holds no text from before the erase.
- `delete_user_cache` swallows a failed `get` of the session pointer and of each `session:*` blob (`redis_cache.py`, two `except` blocks). A blob that could not be read may be the user's. Let both raise. Keep skipping a blob that is not JSON.
- `WeaviateUnavailableError` has a fixed text. `delete_user_data` puts `str(e)` of the client into its message, and the shared core logs it. Use the collection name and the error type.
- `PostgresRepository.delete_user_data`: refuse when `get_current_user_id() != str(user_id)`. Under FORCE RLS a wrong context deletes 0 rows and reports success. No existing test calls the real method without a context.
- `initialize()` in strict re-raises the original error; change both `error=str(e)` to `error_type`. Reword the D-14 comment above it: it becomes true with this task (residual RR1-LA-SEC-1-COMMENT, ledger 2026-11-24, given to this task with a RED test).
- `delete_user_data`: with no stores, skip `erase` (`test_erase_without_stores_leaves_caller_guc_untouched`).
- Real infra: also erase a user whose session blob has no uid in the key, and check that the other user's four tables are untouched, not only `memory_records`.
- Take store names from the report for the log. `ErasureReport.failed` holds exception text today; do not log it.

**Rulings to take**
- The direct `DELETE /user/{id}` does not mark the user as erased in memory: a user may clear their memory and keep the account - cost if wrong: see the unowned item on late writes.
- The `weaviate` check is critical, as in the brief: a store that cannot be erased must be visible - cost if wrong: in dev with Weaviate on and down, `/ready` is 503.

- [integrator] After the registration call WS-14.13's `watch_late_consumer(runtime, ...)`, here and in 18.12.

**Hand-offs to tick:** `handoffs.md:83` (W172-REP-1), 17.11's part, which closes the line; the two ledger residuals of 2026-11-03 (DAT-2, a Weaviate failure is swallowed) and 2026-11-24. `handoffs.md:125` (the shared core logs `str(exc)`) is not yours: it belongs to WS-14.13.

**Proof:** the new unit files, `services/memory_service/tests`, `tests/realinfra/memory-service`, `tests/integration/test_session_lifecycle.py`, `tests/contracts`, `tests/bootstrap/test_service_conformance.py -k memory`.

## WS-17.12 (ready-with-addenda)

**Stale or wrong in the brief**
- **`can_access_subject` is `async`** (WS-07.8 brief), not a plain function. Called without `await` it returns a coroutine, which is always true: every clinician and every user would get in. `_authorize` becomes `async`, and every route awaits it. The test's stub must be `async def _deny(principal, subject): return False`.
- **The metadata formula drops WS-17.7's crisis keys.** `{**_strip_reserved(metadata), "role": ..., "emotion": ...}` must be followed by 17.7's server-set `crisis_categories`, `lexicon_version` and `crisis_source`. Order: caller's (stripped), role and emotion, then the crisis keys. 17.7 already sets its three keys last and drops them from the caller, so the new part here is `role`, `emotion` and `is_safety_critical`.
- `AddMessageRequest.role` is `schemas.py:173`, today `user|assistant|system`. No caller and no test sends `system`.
- "Real infra: no" is not enough. This is the first path on which RLS runs as somebody other than the caller.

**Files to declare** (beyond the brief)
- `services/memory_service/tests/test_mvp_059_api_ownership.py` (from 17.4): `test_mvp_059_the_staff_bypass_is_unchanged_until_ws_17_12` ends here. Replace it with: admin 403 on every route except DELETE; unassigned clinician 403 on every route; assigned clinician 200 or 201 on every route except DELETE. Remove `_STAFF_ROLES`.
- `tests/realinfra/memory-service/test_mvp_120_clinician_scope_pg.py` (new): an assigned clinician stores and reads a record of the patient through the API as `solace_app`; an unassigned one gets 403 and the RLS user stays the clinician; an admin gets 403. Insert the users and the `clinician_patient_assignments` row as superuser.

**Real dependencies:** WS-07.8, WS-17.4, WS-17.7. Plan edge WS-17.11: lane only.

**Must do**
- Call `can_access_subject`, then `set_subject_context`, as the brief says, both imported by name into `api.py`. `authorize_subject` does the same in one call, but its 403 body is an object and the memory tests patch the name in `api.py`.
- DELETE keeps self-or-admin; add `superadmin` nowhere (17.4 allows `admin` only).
- `_authorize` stays the first statement of a handler. 17.14 adds one line before the check.
- `_require_session_owner` raises only when an **active** session with that id belongs to another user. An unknown id must keep working: the orchestrator derives session ids (uuid5) and never calls `/session/start`. Add that case, and one for `/consolidate`.
- Map `SessionOwnershipError` before the 503 mapping that 17.5 added.
- `/store`: strip the reserved keys as well, `role` included. No client of the platform calls `/store` with a role. Without it 17.9 reads "user".
- Reserved keys: take the constant from what 17.7 really writes, not from the brief's list.

**Rulings to take**
- A database error in the access check is a refusal: let it raise (500), never fall back to a role - cost if wrong: a clinician sees an error while Postgres is down.
- 404, not 403, for a foreign session, as in the brief: it does not confirm that the session exists.

**Hand-offs:** the known gap that W2 records ("from 17.5 to 17.12 staff get empty reads and 503 on writes") closes here: tick it and say so. R-17-11 (no system turns) is met by WS-11.12.

**Proof:** the new files, `services/memory_service/tests`, `tests/realinfra/memory-service`, `tests/integration/test_session_lifecycle.py`, `tests/contracts` (the orchestrator and therapy contracts of 17.17 and 17.18 run against these routes).

## WS-17.13 (ready-with-addenda)

**Checked:** `_generate_embedding` posts to the OpenAI endpoint (`service.py:125-143`) and is the only HTTP client in the service. `MEMORY_EMBEDDINGS_PROVIDER: none` is already in `docker-compose.yml:570` and `env-contract.yaml:428`. `OPENAI_API_KEY` is in neither the env contract nor `.env.example`, so request R-17-02 needs nothing for this task.

**Stale or wrong in the brief**
- "No route logs request text" is not enough for "no raw query text in logs". The service logs `error=str(e)` in 41 places (`service.py`, `weaviate_repo.py`, `hybrid_search.py`, `redis_cache.py`, `rag_pipeline.py`, `consolidation.py`, `knowledge_graph.py`, `events.py`). Errors of the vector client carry the query or the stored text.
- `import os` in `service.py` stays: `initialize()` reads `MEMORY_ENVIRONMENT`.

**Files to declare** (beyond the brief): the seven files named above besides `service.py`. Only the log lines, plus `output.error = str(e)` in `consolidation.py:143` (set the error type).

**Real dependencies:** WS-17.4 (`memory_api`), WS-17.5 (it rewrites `store_memory`). Plan edge WS-17.12: lane only. Can run right after 17.10.

**Must do**
- Replace every `error=str(...)` by `error_type=type(e).__name__`, and every `logger.exception(` that is left after 17.5 and 17.6 by `logger.error(..., error_type=...)`. Add a source guard to the new file: no `error=str(` and no `logger.exception(` under `services/memory_service/src`.
- Add an egress guard: no module under `src` imports `httpx`, `requests`, `aiohttp`, `openai` or `anthropic`.
- `/retrieve`: `query_present`, `query_length`. The brief's test already covers the text; add the same check for `/store`, `/session/message` and `/context`.
- `VectorRecord.embedding=[]` is sent as `vector=None` (`weaviate_repo.py:187`), which is right.
- Log `memory_semantic_retrieval_disabled` once, in the lifespan.

**Rulings to take**
- In strict, `build_memory_service` refuses `WEAVIATE_ENABLED=true` with `StartupDependencyError("weaviate", ...)`. D-04 (owner, 2026-10-19) says "Weaviate writes off", nothing enforces it, the text would be stored in clear, and after 17.10 nothing reads it. No test, compose file or overlay turns it on. `test_ws04_f2_...` builds `MemoryService` directly and is not affected. Test staging, production, and the bare variable. Cost if wrong: one check to remove when a vendor is approved.

**Hand-offs:** none open. **Proof:** the new file, `services/memory_service/tests`, `tests/integration/test_session_lifecycle.py`, `tests/deploy/test_mvp_002_weaviate_health.py`, `tests/deploy/test_env_contract.py`.

## WS-17.14 (ready-with-addenda; after WS-09.12)

**Stale or wrong in the brief**
- **"Body routes rely on the request-context subject" is not what WS-09.12 builds.** Without `subject=` it records `principal.user_id`. A clinician who reads a patient's context would be audited as reading their own data. The brief's test uses one user for both and cannot see this.
- The request context is not enough either: on a refusal it still holds the caller, so the row would not say whose data was refused.

**Do this instead**
- In `api.py`: a `ContextVar` `_requested_subject` (default `None`). `_authorize` sets it to `str(subject)` as its first line, before the check. Every body route uses `Depends(audit_phi_access("memory", subject=lambda _request: _requested_subject.get()))`; `/profile/{user_id}` and `DELETE /user/{user_id}` use `request.path_params.get("user_id")`. The handler and the exit of the dependency run in the same task (FastAPI 0.133), so the value is visible.
- This needs WS-09.12 to call `subject(request)` **after** the `yield`. Its text implies that and does not say it. Check it before you start; tell WS-09.12's builder now.

**Files to declare:** as in the brief.

**Real dependencies:** WS-09.12, WS-17.12. WS-04.10 configures the writer; until it lands `audit()` only counts a failure. The unit tests do not need it.

**Must do**
- Tests to add: a clinician allowed on a patient's `/context` gives `actor_id` = clinician and `subject_user_id` = patient; the same with a refusal gives outcome `DENIED` and still the patient; an on-behalf-of token gives `actor_type="service"`; an admin DELETE gives `PHI_DELETE` with the target as subject; a foreign session (404) is `DENIED`.
- One test over `router.routes`: every route but `/status` writes exactly one row. Reuse the route list of `test_mvp_059_api_ownership.py`.
- No body, query or session text in the recorded values. The route is the template, not the path.
- Two requests in a row from different users: the second row names the second subject.

**Hand-offs:** none open. **Proof:** the new file, `services/memory_service/tests`, `tests/contracts`, `tests/bootstrap/test_service_conformance.py -k memory`.

## WS-18.12 (ready-with-addenda)

**Stale or wrong in the brief**
- **`NOT EXISTS` does not close the race between two processes.** At READ COMMITTED, an upsert that started before the tombstone was committed does not see it, and the erase does not see the uncommitted new row. Both commit, and the profile is back. The `_erased` set helps only inside one process. In both transactions take a lock first: `await conn.fetchval("SELECT pg_advisory_xact_lock(hashtextextended($1, 0))", f"personality:{user_id}")`, as its own statement. Use `fetchval`: `recording_cpm` does not put it in `.executed`, so `executed[0]` is still the upsert that 18.4's and this task's tests read.
- The per-user lock may already be there. W2 readiness tells 18.5 to add `ProfileStore.user_lock(user_id)` in exactly this shape. Check 18.5's report. Then only the `_erased` checks are new.
- `TraitDetector.assess` in the test comes from WS-18.6.
- "Strict with no plane raises" needs two arguments: `StartupDependencyError("event_plane", ...)`. The runtime refuses first; keep it.
- "Drops the lock when unlocked": do not. A waiter that has just been woken holds the old lock object while `locked()` is false. Keep the lock; WS-18.16 bounds the store.

**Files to declare** (beyond the brief)
- `services/personality_service/tests/test_mvp_172_erasure_contract.py` (new, producer verification) and `tests/contracts/expected_failures.yaml` (the personality entry only).
- `services/personality_service/tests/test_service.py` only if 18.5 left `ProfileStore.save` and `delete` taking the lock. `test_gdpr_erasure.py` and `test_rls_guc.py` stay unedited (they import the module function `build_user_data_erasure` and count on `ErasureIncomplete`).

**Real dependencies:** WS-14.13 (only the registration, its test and the contract test), WS-18.3 (table), WS-18.4 (repository and fixtures), WS-18.5 (`domain/errors.py`, lock), WS-18.6, WS-18.8 (same `api.py`). WS-06.8 is done.

**Must do**
- In the `INSERT ... SELECT`, cast each parameter (`$2::uuid`, `$3::jsonb`, ...). Keep the arguments in column order: 18.4's `_insert_values` pairs them.
- `delete_user_data` returns the rows deleted without the tombstone (`total_deleted == 1`). Second erase: 0 rows, no error, first `erased_at` kept.
- Refuse the delete when `get_current_user_id() != str(user_id)` (0 rows under RLS would read as success). The callers all run as the user.
- Check `_erased` also in `_get_cached_profile` before it caches a loaded row, so that `/style` and `/adapt` cannot bring a profile back into the cache during an erase. Both then give the default style, not 410.
- `_persist_profile` re-raises `ProfileErasedError`; put that clause before the one for `ProfilePersistenceError`, in `api.py` too (before `except Exception`).
- `DELETE /user/{id}` logs `failed=e.failed`, which holds exception text: log `sorted(e.failed)`.
- Real infra, to add: two connections, erase and upsert at the same time, ten rounds; the profile is never there afterwards. And `erase` for a user without a profile still writes the tombstone.

**Rulings to take**
- The direct `DELETE /user/{id}` also writes the tombstone, as the brief has it. A user who clears only the personality data gets default style from then on, and `/detect` answers 410 - it fails closed, and no client offers this alone - cost if wrong: a route to lift the tombstone.
- `solace_app` keeps the default DML on the tombstone table. Better: tell WS-18.3 now (still `todo`) to add `REVOKE UPDATE, DELETE ON personality_erasure_tombstones FROM solace_app` in slot 021; nothing needs them, because the insert is `ON CONFLICT DO NOTHING`. If 18.3 has landed without it, leave the slot alone: RLS limits a wrong delete to that user's own row - cost if wrong: a bug running as that user can remove the marker.

**Hand-offs:** WS-18.3's note "consider revoking UPDATE and DELETE; test that an erased profile cannot come back" (W2 readiness): answered above. No other open line names it.

**Proof:** the new files, `services/personality_service/tests`, `tests/realinfra/personality-analytics`, `tests/contracts`, `tests/bootstrap/test_service_conformance.py -k personality`; `tests/migrations` too if slot 021 changes.

## WS-18.13 (ready-with-addenda)

**Stale or wrong in the brief**
- **Its first test may be green before you start.** W2's 18.10 already changes the `event_processing_failed` line (readiness ruling). Then the RED comes from the UUID warning (`consumer.py:67`), `consume_loop_error` (460) and `batch_event_failed` (485), and from the next point. Paste a RED for each.
- **`event_type` and `event_id` are not safe as given.** They come from the raw event. An event whose `event_id` is an e-mail address, or whose type is free text, would be logged as it is. Log the parsed UUID (nil UUID when invalid), and the event type only if it is in `EVENT_REGISTRY`, else `"unregistered"`. Test both with `jane.doe@example.com`.

**Files to declare** (beyond the brief)
- `services/analytics-service/src/repository.py`: line 48 logs `value=`, and eight lines log `error=str(e)`. `main.py` does not wire the repository today, but it is the same defect and the title says "analytics logs". Log lines only.

**Real dependencies:** WS-18.9 (`handle_event`), WS-18.10. WS-18.11: same file, lane only.

**Must do**
- Test `handle_event` as well: a failing aggregator and a payload that cannot be parsed. No payload value in the log, and the `NonRetryableEventError` text is fixed (it goes to the DLQ row).
- Drive `consume_loop_error` and `batch_event_failed` through `_process_batch` and a bad queue item.
- Add a source guard: no `error=str(`, `event_data=` or `value=str(` in `services/analytics-service/src`.
- Leave `user_id` at debug level in `aggregations.py:439`: an id, not PHI.
- [integrator] **Second commit, after WS-06.11:** dead letters of analytics hold a user's events, and D-24 covers all dead-letter rows. In `services/analytics-service/src/main.py` subscribe the group `solace-group-erasure-analytics-service` to `user.deleted` with a small handler that calls `erase_user_events(user_id)` and publishes no completion (analytics is not one of the seven, 14.16). Do not use 14.13's handler: it refuses a service without stores. One test in the service's suite.

**Hand-offs:** closes the analytics half of A-3 that 18.7 passes on ("logs are WS-18.13"): `handoffs.md:38`, if 18.7 did not tick it. **Proof:** the new file, `services/analytics-service/tests`, `tests/build/test_mvp_038_lint_gate.py`.

## WS-18.14 (ready-with-addenda)

**Checked:** the eight routes exist and depend on `get_current_user` only. `Role` has `admin` and `superadmin`. No service, E2E test, dashboard or contract calls an analytics read route, so nothing else breaks. `test_api.py` uses `roles=["user", "admin"]` and stays unedited.

**Stale or wrong in the brief**
- `/events/ingest` and the `except ImportError` stub are different after 18.10 (a service permission, one more name in the stub). Delete the whole stub.
- After the change `get_current_user` and `get_current_service` may be unused in `api.py`: drop what is unused.

**Files to declare:** as in the brief.

**Real dependencies:** WS-18.10 (same imports); WS-07.4 is done. Plan edge WS-18.13: lane only.

**Must do**
- Use `Role.ADMIN.value` and `Role.SUPERADMIN.value` for `ANALYTICS_READ_ROLES`; `require_roles` compares strings.
- Tests to add: an on-behalf-of principal (`roles=["user"]`, `via_service` set) gets 403; no token gets 401; one test over `router.routes`: every route except `/events/ingest` refuses a principal with role `user`, so a new route cannot be missed.
- The role check runs before the 503 of `get_aggregator`: put it first in the signature and test one route with no dependencies set.

**Rulings to take**
- Clinicians get no dashboard (D-18, D-21), as in the brief - cost if wrong: one role in a tuple.

**Hand-offs:** R-18-06: WS-07.11 (W4) adds MFA for staff roles; name `ANALYTICS_READ_ROLES` in the report for it. **Proof:** the new file, `services/analytics-service/tests`, `tests/build/test_mvp_038_lint_gate.py`, `tests/security`.

## Work no task owns

- **Late writes after an erasure in memory.** Personality has a tombstone; memory has none. A turn that is running, or a token that still works (up to 15 minutes, D13), can write rows after `user.deleted` was handled, and nothing deletes them. The same gap is noted for therapy and diagnosis (WS-15.13, WS-16.13). [integrator] one fix for all services: WS-14.F3 publishes the request again 1 h and 23 h later (`_order.md`, section 8).
- **Personality has no PHI access audit.** Its SPEC says `audited=True` and memory, therapy, diagnosis and user-service adopt `audit_phi_access`, but no task does it for personality (the WS-18 plan says so itself). Proposed: a small WS-18.F1 after WS-09.12 and 18.12, five routes. Its service-token routes need `audit()` directly: `audit_phi_access` depends on `get_current_user`.
- **`ErasureReport.failed` and `erasure_store_failed` carry `str(exc)`** (`gdpr/erasure.py`, `handoffs.md:125`). WS-14.13's brief does not list that file. It should: one line each, and `tests/solace_infrastructure/test_gdpr_erasure.py:82` pins the text (`"boom" in report.failed[...]`), so that test changes with it.
- **WS-09.12 must call `subject(request)` after the `yield`** (17.14 depends on it). Its brief does not say so.
- **Several processes.** In-process copies of a second worker survive an erasure (see the rules). Pin one worker in a deploy test, together with the W2 item on one turn per thread.
- Redis keeps the last 20 messages in clear for up to 4 hours (known W2 item, still without an owner). 17.11 erases them; it does not encrypt them.
