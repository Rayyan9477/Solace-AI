# Runbook: secrets

How each container gets its secrets, what a developer does with them, and how an operator creates, renders, rotates and
re-keys them for staging and production (D-07, IF-22, MVP-348, MVP-349).

## The one contract

- A secret is a file, `/run/secrets/<SOURCE>`, that only the containers which read it mount. The container's
  environment holds its path (`<NAME>_FILE`), never the value, so `docker inspect` shows no secret.
- `docker/entrypoint.sh` loads each file into the variable the program reads. Postgres and Grafana load their own.
- `deploy/env/env-contract.yaml` lists every secret, its format and its readers.

| Profile | Where the files come from |
|---|---|
| dev, `docker compose up` | `.env`, else the public dev-only defaults in `docker-compose.yml` |
| dev with `docker-compose.secrets.yml` | one file per secret in `SOLACE_SECRETS_DIR` (default `./.secrets/dev`) |
| strict, `docker-compose.prod.yml` | one file per secret in `SOLACE_SECRETS_DIR`; nothing is read from an env file |

Strict does not start a container on an empty file of a required secret; the log says
`require-secrets: the file <NAME> in SOLACE_SECRETS_DIR holds no value`. The optional secrets are empty files when they
are not used; `docker-compose.prod.yml` lists them. An `ALERTMANAGER_SMTP_USERNAME` needs its password in the file
`ALERTMANAGER_SMTP_PASSWORD`: strict ignores that line, like every secret, in the env file.

The dev-only defaults protect nothing: anyone can read them in the repository. Use synthetic data only. Strict never
reads them, and the start-up guards refuse the ones every service needs.

`docker compose exec` skips the entry script. Put it before a command that needs a secret:

```bash
docker compose exec -T user-service /app/docker/entrypoint.sh python -m scripts.provision_clinician --help
```

## Change a secret on a running stack

**A changed secret does not reach a running container.** Compose does not compare the content of the files. After a
change in `.env`, in `SOLACE_SECRETS_DIR` or of the overlay, `docker compose up -d` answers `Running` and every service
keeps the old value, also one that you revoked. Recreate the whole stack:

```bash
docker compose up -d --force-recreate      # strict: with the same --env-file and -f options as always
```

- `docker compose restart` is not enough: a value from `.env` never arrives that way.
- Do not recreate one service alone. The others keep the old value, and a new Redis password then locks one side out.
- The Postgres roles keep the passwords of the first start. Dev: `docker compose down -v` first, which deletes the
  database. Never do that in strict: change the password in the database as well ([Database passwords](#database-passwords)).
- Stored data keeps its encryption key. In dev, `down -v` before a change of one; in strict, see [Rotate a secret](#rotate-a-secret).

## Dev: your own generated secrets (optional)

```bash
python -m deploy.env.generate_dev_env
docker compose down -v     # only when the stack ran before: its database holds the old passwords
```

Add this line to `.env` in an editor (on Windows with `;` in place of `:`), then run `docker compose up -d`:

```
COMPOSE_FILE=docker-compose.yml:docker-compose.secrets.yml
```

- Do not write the line with a shell command on Windows: PowerShell 5.1 and cmd.exe change the text, and compose then
  cannot read `.env`.
- The `COMPOSE_FILE` line makes every later `docker compose` command use both files. A command that names only the first
  one goes back to the public defaults, or stops with `device or resource busy`. An explicit `-f` replaces the line.
- To go back: `docker compose down -v`, then remove the line.
- The command prints file names only. Git and every image build ignore `.secrets/`.
- Features you did not ask for stay off: the provider keys, SMTP login, SMS token and OAuth secret are empty files. To
  use one, write the value into its file, for example `.secrets/dev/LLM_PORTKEY_API_KEY`, and run
  `docker compose up -d --force-recreate`. The secret lines of `.env` are ignored with this overlay.
- `BASIC_AUTH_PASSWORD` is the password behind `BASIC_AUTH_HASH`. No container mounts it.
- If the command prints `SOLACE_SECRETS_GID=...` or `SOLACE_SECRETS_DIR=...`, put that line into `.env`. The containers
  read the files through that group.
- A container that mounts a missing file does not start: compose reports `bind source path does not exist`.

**Rotate:** `python -m deploy.env.generate_dev_env --rotate`, then `docker compose down -v` and start again. Rotation
replaces every generated value and keeps what you wrote into an optional file. Without `down -v` every service is
locked out: the Postgres roles keep the passwords of the first start, and stored data keeps its old key.

## Strict: staging and production

| What | Where |
|---|---|
| The secrets of an environment | `deploy/secrets/staging.sops.yaml` or `production.sops.yaml`: names in clear, every value encrypted with SOPS. Safe to keep in the tree. |
| The age private key of that environment | With the operator, off the host, never in the repository, an image, a ticket or a chat. One key pair per environment. |
| The public recipients | `deploy/secrets/.sops.yaml`. Public keys only. |
| Earlier versions | `deploy/secrets/history/staging/<UTC timestamp>.sops.yaml` |
| The plaintext | On the host only, in `/run/secrets/staging` (a root-only tmpfs), one 0400 file per secret, owned by the uid that reads it |
| Settings that are no secret | `/etc/solace/staging.env` on the host ([STAGING-BRINGUP](../STAGING-BRINGUP.md), section 1) |

`deploy/secrets/` holds nothing else; `scripts/ci/secret_scan.py` checks it. The examples say `staging`. For production
use `production` everywhere, with its own key and its own values. No command here prints a private key or a password.

What the renderer (`python -m deploy.render_secrets`) does:

- It uses the pinned `sops` only and stops on any decrypt error, a missing or blank required secret, or a target that is
  not on a tmpfs. The files of the last render then stay as they are.
- **Leave an optional secret out of the file; never write an empty value.** SOPS does not encrypt an empty text, and the
  check refuses it. The renderer writes an empty file for it, and the feature stays off. Optional are
  `ENCRYPTION_RETIRED_KEYS_JSON`, `AUDIT_HMAC_RETIRED_KEYS_JSON`, `AUTH_PRIVATE_KEY_PEM`, `GOOGLE_OAUTH_CLIENT_SECRET`,
  `SMS_AUTH_TOKEN` and `ALERTMANAGER_SMTP_PASSWORD`.
- It builds `REDIS_URL`, `DATABASE_URL` and `SAFETY_REPO_POSTGRES_DSN` itself. Do not put them into the file.
- It keeps the three Postgres TLS files that it finds in the directory. They come from `gen_certs`, not from SOPS.

### Create the file of an environment

On the operator's workstation, in the repository root. The commands run in the tools image, which has the pinned `sops`
and `age` and no network. `$HOME/solace-keys` is the private directory for the keys; keep a second copy of each key
offline, because without it the file cannot be read any more.

```bash
docker build -f deploy/sops/Dockerfile -t solace/sops-tools .
install -d -m 0700 "$HOME/solace-keys"
docker run --rm -it --network none --user "$(id -u):$(id -g)" \
  -v "$PWD:/src" -v "$HOME/solace-keys:/keys" solace/sops-tools bash
```

In that shell, make the key pair and the creation rule. A rule for a second environment goes under the first one, by hand.

```bash
export SOPS_AGE_KEY_FILE=/keys/staging.agekey
age-keygen -o "$SOPS_AGE_KEY_FILE" 2>/dev/null && chmod 0400 "$SOPS_AGE_KEY_FILE"
mkdir -p deploy/secrets/
set -C   # from here on, > refuses to overwrite a file
cat > deploy/secrets/.sops.yaml <<EOF
creation_rules:
  - path_regex: staging\.sops\.yaml$
    age: $(age-keygen -y "$SOPS_AGE_KEY_FILE")
EOF
```

Generate every value that we choose ourselves. They go from memory into the encrypted file; nobody sees them.

```bash
python - <<'PY' | sops --config deploy/secrets/.sops.yaml encrypt --filename-override deploy/secrets/staging.sops.yaml \
    --input-type yaml --output-type yaml /dev/stdin > deploy/secrets/staging.sops.yaml
import yaml
from deploy.env.registry import file_secret_sources, load_registry, secret_values_for_render
rows = load_registry()
values = secret_values_for_render(rows, "strict")
issued = {"EMAIL_SMTP_USERNAME", "EMAIL_SMTP_PASSWORD", "BASIC_AUTH_HASH"}
print(yaml.safe_dump({n: values[n] for n in file_secret_sources(rows, "strict") if values[n] and n not in issued}))
PY
```

Type the values that somebody else issued. **Run the last three lines one at a time**: each waits for its value and shows
nothing. The SMTP login is the SES SMTP user name and password (D-12). `BASIC_AUTH_HASH` is the output of
`docker run --rm -it caddy:2.8-alpine caddy hash-password` (another terminal; it prints the hash, not the password).
An optional secret is entered the same way.

```bash
FILE=deploy/secrets/staging.sops.yaml
type_secret() {
  python -c 'import getpass, json, sys; print(json.dumps(getpass.getpass(sys.argv[1] + ": ")))' "$1" \
    | sops set --value-stdin "$FILE" "[\"$1\"]"
}
type_secret EMAIL_SMTP_USERNAME
type_secret EMAIL_SMTP_PASSWORD
type_secret BASIC_AUTH_HASH
```

Check the file before every shipment. It needs no key and names each problem.

```bash
python -m deploy.render_secrets --check --env staging --sops-file deploy/secrets/staging.sops.yaml
```

To look at the file or change it by hand, use an editor on the workstation with the same `sops` version
(`deploy/sops/tools.json`): `sops --config deploy/secrets/.sops.yaml edit deploy/secrets/staging.sops.yaml`. While the
editor is open, the plaintext is in a temporary file on that workstation, so its disk must be encrypted.

### Render on the host

[DEPLOY.md](../../infrastructure/aws-staging/DEPLOY.md), section 6, has the commands: check that the session is not
logged, put the key into a root-only 0400 file on a tmpfs, render with `SOPS_AGE_KEY_FILE`, destroy the key file with
`shred -u`, start the stack.

- **After a reboot or a recovery of the host, `/run/secrets` is empty and the containers do not start.** That is on
  purpose. Repeat the key, the render and the start.
- The Postgres certificate is valid for 365 days: [Renew the Postgres certificate](#renew-the-postgres-certificate).

### Renew the Postgres certificate

On the host, as root, with the tools image of DEPLOY.md, section 6.1. This needs no age key, so do not put one on the host.
A render after a reboot makes a new certificate anyway.

```bash
cd /opt/solace && mountpoint /run/secrets && docker run --rm --network none --user 0 \
  -v /opt/solace:/src:ro --mount type=bind,src=/run/secrets,dst=/run/secrets \
  solace/sops-tools sh -euc '
    test -d /run/secrets/staging
    python -m scripts.db.gen_certs --out /run/secrets/staging --san postgres --force
    chmod 0400 /run/secrets/staging/server.key
  '
```

It makes a new CA too, so recreate the whole stack afterwards (DEPLOY.md, section 6.5).

### Rotate a secret

In the shell of the tools image, with `SOPS_AGE_KEY_FILE` exported as above. First keep the current file:

```bash
FILE=deploy/secrets/staging.sops.yaml
mkdir -p deploy/secrets/history/staging/
cp "$FILE" "deploy/secrets/history/staging/$(date -u +%Y%m%dT%H%M%SZ).sops.yaml"
```

Then change the value. A value that a provider issues: get the new one there, use `type_secret` from above, and revoke the
old one only when the stack runs on the new one. A value that we generate:

```bash
new_value() {
  python -c 'import json, sys
from deploy.env.registry import generate_value, load_registry
print(json.dumps(generate_value({v.source: v.format for v in load_registry()}[sys.argv[1]])))' "$1" \
    | sops set --value-stdin "$FILE" "[\"$1\"]"
}
new_value REDIS_PASSWORD
```

The key that signs the user tokens, only when the settings file says `AUTH_ALGORITHM=RS256`. The private key goes straight
into the file. The three lines that are shown are public; they belong in the settings file, as the table says. The id must
be a new one each time.

```bash
new_jwt_key() {
  python -c 'import json, sys
from cryptography.hazmat.primitives.asymmetric import rsa
from cryptography.hazmat.primitives.serialization import Encoding, NoEncryption, PrivateFormat, PublicFormat
key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
public = key.public_key().public_bytes(Encoding.PEM, PublicFormat.SubjectPublicKeyInfo).decode()
private = key.private_bytes(Encoding.PEM, PrivateFormat.PKCS8, NoEncryption()).decode()
print(json.dumps(private.replace("\n", "\\n")))
settings = {"AUTH_ALGORITHM": "RS256", "AUTH_ACTIVE_KID": sys.argv[1], "AUTH_PUBLIC_KEYS_JSON": json.dumps({sys.argv[1]: public})}
for name, value in settings.items():
    print(name, value, sep="=", file=sys.stderr)' "$1" \
    | sops set --value-stdin "$FILE" '["AUTH_PRIVATE_KEY_PEM"]'
}
new_jwt_key staging-2
```

| Secret | How | What happens |
|---|---|---|
| `REDIS_PASSWORD`, `WEAVIATE_API_KEY`, `GRAFANA_ADMIN_PASSWORD` | `new_value` | Nothing else to do. |
| `AUTH_SECRET_KEY` | `new_value` | Every user has to log in again. |
| `EMAIL_SMTP_USERNAME`, `EMAIL_SMTP_PASSWORD`, `BASIC_AUTH_HASH`, `ALERTMANAGER_SMTP_PASSWORD`, `SMS_AUTH_TOKEN`, `GOOGLE_OAUTH_CLIENT_SECRET` | `type_secret` | Never `new_value`: a wrong SMTP login stops every crisis page. Send a test mail afterwards. |
| `AUTH_PRIVATE_KEY_PEM` | `new_jwt_key` | With RS256 only. In `/etc/solace/staging.env` set `AUTH_ACTIVE_KID` to the new id and add the new public key to `AUTH_PUBLIC_KEYS_JSON`; take the old id out when the old tokens have expired. **After a compromise take it out at once**: while it is there, whoever has the old key can sign in as any user. Every user then has to log in again. |
| `POSTGRES_PASSWORD`, `POSTGRES_MIGRATOR_PASSWORD`, `POSTGRES_SUPERUSER_PASSWORD` | `new_value` | Also change the database: [Database passwords](#database-passwords). |
| `ENCRYPTION_MASTER_KEY`, `ENCRYPTION_RETIRED_KEYS_JSON` | the block below | Old records stay readable through `ENCRYPTION_RETIRED_KEYS_JSON`. Never drop an old key while a record or a backup needs it. |
| `AUDIT_HMAC_KEY`, `AUDIT_HMAC_RETIRED_KEYS_JSON` | [Rotate the audit key](#rotate-the-audit-key) | Older audit rows stay verifiable through `AUDIT_HMAC_RETIRED_KEYS_JSON`. **Never change the key without it**, and do not use `new_value` alone. |
| `ENCRYPTION_SEARCH_HASH_SALT`, `FERNET_TOKEN_KEY`, `FERNET_FIELD_KEY`, `USER_SERVICE_FIELD_ENCRYPTION_KEY` | **Do not change** | There is no way to keep the old value next to the new one: search or stored user data would be lost. After a compromise the owner decides. |

The PHI master key. `OLD_ID` is the current `ENCRYPTION_KEY_ID` of the settings file (`k1` when it is not set):

```bash
OLD_ID=k1
sops decrypt --output-type json "$FILE" | python -c 'import json, sys
values = json.load(sys.stdin)
retired = json.loads(values.get("ENCRYPTION_RETIRED_KEYS_JSON") or "{}")
if sys.argv[1] in retired:
    sys.exit("this id is retired already: OLD_ID must be the current one")
retired[sys.argv[1]] = values["ENCRYPTION_MASTER_KEY"]
print(json.dumps(json.dumps(retired)))' "$OLD_ID" | sops set --value-stdin "$FILE" '["ENCRYPTION_RETIRED_KEYS_JSON"]' \
  && new_value ENCRYPTION_MASTER_KEY
```

Then set a new id, for example `ENCRYPTION_KEY_ID=k2`, in `/etc/solace/staging.env`, for the same start.

Finish every rotation with `--check`, a new checkpoint, a new shipment, a render and `docker compose up -d --force-recreate` with all of the
stack's files (DEPLOY.md, sections 5 and 6). Check that every service is healthy, then revoke the old value.

### Rotate the audit key

Every audit row carries the id of the key that signed it. The new key signs from now on, and the old one goes into
`AUDIT_HMAC_RETIRED_KEYS_JSON`, where it only verifies. In the shell of [Rotate a secret](#rotate-a-secret), with
`FILE`, the history copy and `new_value` from there. First note the `tip_seq` and `tip_hash` of a verify run (below).

```bash
retire_audit_key() {   # $1: the file whose AUDIT_HMAC_KEY goes into the retired list of $FILE
  python -c 'import json, subprocess, sys
source, target = sys.argv[1:]
def values(path):
    return json.loads(subprocess.check_output(["sops", "decrypt", "--output-type", "json", path]))
old = values(source)["AUDIT_HMAC_KEY"]
retired = json.loads(values(target).get("AUDIT_HMAC_RETIRED_KEYS_JSON") or "[]")
if old not in retired:
    retired.append(old)
subprocess.run(["sops", "set", "--value-stdin", target, json.dumps(["AUDIT_HMAC_RETIRED_KEYS_JSON"])],
               input=json.dumps(json.dumps(retired)), text=True, check=True)' "$1" "$FILE"
}
retire_audit_key "$FILE" && new_value AUDIT_HMAC_KEY
```

Then finish as for every rotation (above): `--check`, checkpoint, shipment, render, and recreate **all services in one
rollout** with `docker compose up -d --force-recreate`; a service left out keeps signing with the old key. On the host,
check the whole trail; the answer must be `"ok": true`:

```bash
docker compose exec -T user-service /app/docker/entrypoint.sh python -m solace_security.audit_runtime verify
```

Add `--expect-tip SEQ:HASH` with the values that you noted before: it fails when that row was removed or changed.

**If the retired list is forgotten**, nothing refuses to start and nothing is lost, but the trail no longer verifies: the
command answers `"ok": false` with the reason `unknown_key` at the first older row, checks no row after it, and
`user-service` logs `audit_chain_verify_failed`. There is no alert for it, so run the command after every rotation. Put the
old key back from the history copy that you made before the change, then render and recreate again:

```bash
OLD_FILE=deploy/secrets/history/staging/20260101T000000Z.sops.yaml   # the copy from before the change
retire_audit_key "$OLD_FILE"
```

**When an old key may be dropped:** only when no row that it signed is left in `audit_events` or in a backup that could be
restored. The trail is append-only and kept for 6 years, so keep every retired key for that long. Do not shorten the list
after a compromise either. A leaked key still verifies the rows of its time: whoever has it and can write to the database
can add rows that pass, so treat a row signed with it after the rollout as forged.

### Database passwords

The roles keep the password of the first start, so change them in the database too. On the host, after the render and with
the two `COMPOSE_` variables of DEPLOY.md, section 6. Services cannot reach the database between the first and the last line.

```bash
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
docker compose up -d --force-recreate
```

### Re-key after a compromise

When a private key may have leaked, whoever has it can read every value of that file and of its history. So replace the
key pair, then every value. In the shell of the tools image, with the old key still in `SOPS_AGE_KEY_FILE`:

```bash
age-keygen -o /keys/staging-2.agekey 2>/dev/null && chmod 0400 /keys/staging-2.agekey
sed -i "s/$(age-keygen -y /keys/staging.agekey)/$(age-keygen -y /keys/staging-2.agekey)/" deploy/secrets/.sops.yaml
```

```bash
FILE=deploy/secrets/staging.sops.yaml
sops --config deploy/secrets/.sops.yaml updatekeys --yes "$FILE"
export SOPS_AGE_KEY_FILE=/keys/staging-2.agekey
sops rotate -i "$FILE"
```

1. `updatekeys` changes who can open the file, and `sops rotate` encrypts it with a new data key. Neither changes a value.
2. Now rotate every value with the table above, the PHI master key through `ENCRYPTION_RETIRED_KEYS_JSON`. Revoke the
   issued ones at their providers.
3. Make a new checkpoint, ship it, render with the new key and start the stack.
4. The owner decides about the values that cannot change, and whether the leak must be reported.
5. Destroy every copy of the old private key, as soon as nobody needs an earlier version of the file. Copies of the old
   files that others already have stay readable with the leaked key; that is why step 2 is not optional.

Do the same when an operator who had the key leaves.

## Clean the keys out of a working-tree `.env` (owner, once)

Old `.env` files hold live provider keys. The scan prints names, never a value.

1. In the repository root: `python -m deploy.env.scan_env_file .env`. It lists every variable that is a secret and
   holds a value, also one in a commented-out line, and exits 1 when there is one. `line N: cannot be read as
   NAME=value` marks a line that may hold a part of a value, for example of a key without quotes or without its END
   line: open the file at that line and clean it by hand. `--blank` never changes such a line.
2. At each provider, revoke every key it lists and issue a new one.
3. `python -m deploy.env.scan_env_file .env --blank`. It empties exactly those values, with any note behind them;
   every other line stays. A running dev stack keeps the old keys until `docker compose up -d --force-recreate`.
4. Run step 1 again. It must print `no secret holds a value` and exit 0.
5. Read the comments that are left: the scan does not judge free text, such as a key without its name.
6. Record in the ledger who did it and when. Never record a value.

A new key that a developer still needs goes into that developer's generated directory, never back into `.env`.
