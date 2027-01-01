# Runbook: secrets

How each container gets its secrets, what a developer does with them, and how an operator creates, renders, rotates and
re-keys them for staging and production (D-07, IF-22, MVP-348, MVP-349).

## The one contract

- A secret is a file, `/run/secrets/<SOURCE>`, that only the containers which read it mount. The container's
  environment holds its path (`<NAME>_FILE`), never the value, so `docker inspect` shows no secret.
- `docker/entrypoint.sh` loads each file into the variable the program reads. Postgres and Grafana load their own.
- `SERVICE_TOKEN_PRIVATE_KEY_PEM.<service>` is one file per service, the key that signs its service tokens. Only that
  service mounts it, as `/run/secrets/SERVICE_TOKEN_PRIVATE_KEY_PEM`; a message of its container names it so. Only
  user-service mounts `AUTH_PRIVATE_KEY_PEM`, the key that signs the user tokens. Everybody gets the public keysets.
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
reads them. A strict service looks for these public values in every secret file that it reads, and refuses to start with one. It also refuses a
required secret that is weak, or that came as a plain variable and not from a file. The log names the variable and the reason, never the value. The
commands of this page make values that pass. One that you make by hand needs 32 random characters or more: `python -c 'import secrets; print(secrets.token_urlsafe(32))'`.
A word, a date or a repeated pattern is refused.

`docker compose exec` skips the entry script. Put it before a command that needs a secret:

```bash
docker compose exec -T user-service /app/docker/entrypoint.sh python -m scripts.provision_clinician --help
```

## Change a secret on a running stack

**A changed secret does not reach a running container.** Compose does not compare the content of the files. After a
change in `.env`, in `SOLACE_SECRETS_DIR` or of the overlay, `docker compose up -d` answers `Running` and every service
keeps the old value, also one that you revoked. Recreate the whole stack. **In strict, first
[stop the services in order](deploy.md#stop-the-services-in-order)**: this command alone stops the database before the services, and
a crisis of that moment would be lost.

```bash
export SOLACE_IMAGE_TAG=<PRESENT_TAG>      # as the last start had it; "docker compose images" shows it
docker compose up -d --force-recreate --no-build      # strict: with the same --env-file and -f options as always
```

- **Never leave the tag out.** Compose then takes the tag `dev`: an old release that was once built under that name starts, becomes
  healthy, and nothing says so. Afterwards the column `IMAGE` of `docker compose ps -a` must show your tag.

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
- A container that mounts a missing file does not start: compose reports `bind source path does not exist`. After an
  update that added a secret, make the files again with `--rotate` (next lines).
- User tokens are signed with HS256 in dev. The generated files hold signing keys too: with the overlay, set
  `AUTH_ALGORITHM` to `RS256` and `AUTH_ACCEPT_LEGACY_HS256` to `false` in `.env`, and dev signs and checks user tokens
  as strict does. With the first one alone, every service still accepts an HS256 user token, which strict refuses.

**Rotate:** `python -m deploy.env.generate_dev_env --rotate`, then `docker compose down -v` and start again. Rotation
replaces every generated value and keeps what you wrote into an optional file. Without `down -v` every service is
locked out: the Postgres roles keep the passwords of the first start, and stored data keeps its old key.

## Strict: staging and production

| What | Where |
|---|---|
| The secrets of an environment | `deploy/secrets/staging.sops.yaml` or `production.sops.yaml`: names in clear, every value encrypted with SOPS. Safe to keep in the tree. |
| The age private key of that environment | With the operator, off the host, never in the repository, an image, a ticket or a chat. One key pair per environment. |
| The public recipients | `deploy/secrets/.sops.yaml`, and the custodians' in `deploy/secrets/escrow-recipients.txt`. Public keys only. |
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
  `ENCRYPTION_RETIRED_KEYS_JSON`, `AUDIT_HMAC_RETIRED_KEYS_JSON`, `AUTH_RETIRED_PUBLIC_KEYS_JSON`,
  `GOOGLE_OAUTH_CLIENT_SECRET`, `SMS_AUTH_TOKEN` and `ALERTMANAGER_SMTP_PASSWORD`.
- It builds `REDIS_URL`, `DATABASE_URL`, `SAFETY_REPO_POSTGRES_DSN`, `AUTH_PUBLIC_KEYS_JSON`, `AUTH_ACTIVE_KID` and
  `SERVICE_TOKEN_PUBLIC_KEYS_JSON` itself. Do not put them into the file.
- It stops on a signing key that is no RSA key of 2048 bits or more, and when two signers hold the same key.
- It writes `key-ids.json`: which keys this environment has, by ids that say nothing about the keys. Each backup gets a copy.
- It keeps the three Postgres TLS files that it finds in the directory. They come from `gen_certs`, not from SOPS.

### Create the file of an environment

On the operator's workstation, in the repository root. The commands run in the tools image, which has the pinned `sops`
and `age` and no network. `$HOME/solace-keys` is the private directory for the keys; keep a second copy of each key
offline, because without it the file cannot be read any more. On Windows, read [On Windows](#on-windows) first and start the shell the
way it says; the blocks that run inside the shell are the same.

```bash
docker build -f deploy/sops/Dockerfile -t solace/sops-tools .
install -d -m 0700 "$HOME/solace-keys"
docker run --rm -it --network none --user "$(id -u):$(id -g)" \
  -v "$PWD:/src" -v "$HOME/solace-keys:/keys" solace/sops-tools bash
```

First fill `deploy/secrets/escrow-recipients.txt` ([Escrow](#escrow)); without it the next block stops. In that shell, make the key
pair and the creation rule. **For production, type every block of this section again with `production` in place of `staging`,** also when the files of
staging are there: the rule goes under the first one, and nothing of staging changes. A block that says `NOT written` has changed nothing; correct what it
names and type it again.

```bash
export SOPS_AGE_KEY_FILE=/keys/staging.agekey
age-keygen -o "$SOPS_AGE_KEY_FILE" 2>/dev/null && chmod 0400 "$SOPS_AGE_KEY_FILE"
ESCROW=$(tr -d '\r' < deploy/secrets/escrow-recipients.txt | grep '^age1' | paste -sd, -)
KEY=$(age-keygen -y "$SOPS_AGE_KEY_FILE")
RULES=deploy/secrets/.sops.yaml
if [ -z "$ESCROW" ]; then echo "NOT written: the escrow list is empty"
elif [ -z "$KEY" ]; then echo "NOT written: there is no key in $SOPS_AGE_KEY_FILE"
elif grep -qs 'path_regex: staging' "$RULES"; then echo "NOT written: $RULES has a rule for staging already"
else
  [ -s "$RULES" ] || echo "creation_rules:" > "$RULES"
  cat >> "$RULES" <<EOF
  - path_regex: staging\.sops\.yaml$
    age: $KEY,$ESCROW
EOF
fi
```

Generate every value that we choose ourselves, the ten signing keys included. They go from memory into the encrypted file;
nobody sees them. The file gets its name only when it is whole, and one that is there already stays as it is.

```bash
FILE=deploy/secrets/staging.sops.yaml
if [ -e "$FILE" ]; then echo "NOT written: $FILE exists already"
elif python - <<'PY' | sops --config deploy/secrets/.sops.yaml encrypt --filename-override "$FILE" \
    --input-type yaml --output-type yaml /dev/stdin > "$FILE.new" && grep -q AUTH_SECRET_KEY "$FILE.new"
import yaml
from deploy.env.registry import file_secret_sources, load_registry, secret_values_for_render
rows = load_registry()
values = secret_values_for_render(rows, "strict")
issued = {"EMAIL_SMTP_USERNAME", "EMAIL_SMTP_PASSWORD", "BASIC_AUTH_HASH"}
print(yaml.safe_dump({n: values[n] for n in file_secret_sources(rows, "strict") if values[n] and n not in issued}))
PY
then mv "$FILE.new" "$FILE" && echo "written: $FILE"
else rm -f "$FILE.new"; echo "NOT written: the message above says why"
fi
```

Type the values that somebody else issued. **Run the last three lines one at a time**: each waits for its value and shows
nothing. The SMTP login is the SES SMTP user name and password (D-12). On AWS the tool makes it and puts it into the file:
`.venv\Scripts\python.exe -m deploy.aws smtp-credentials --apply`, in PowerShell, after you have left this shell. Then leave the two lines `EMAIL_SMTP_` out.
`BASIC_AUTH_HASH` is the output of
`docker run --rm -it caddy:2.8-alpine caddy hash-password` (another terminal; it prints the hash, not the password).
An optional secret is entered the same way. When `alert_relay_user` of the owner's settings (`ALERTMANAGER_SMTP_USERNAME`) names a login, this is
one of them: `type_secret ALERTMANAGER_SMTP_PASSWORD`. Without it Alertmanager does not start.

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

Check the file before every shipment. It needs no key and names each problem, also when the file is not encrypted to every
custodian, or is encrypted to somebody who is neither a custodian nor the deploy key of `.sops.yaml`.

```bash
python -m deploy.render_secrets --check --env staging --sops-file deploy/secrets/staging.sops.yaml
```

To look at the file or change it by hand, use an editor on the workstation with the same `sops` version
(`deploy/sops/tools.json`): `sops --config deploy/secrets/.sops.yaml edit deploy/secrets/staging.sops.yaml`. While the
editor is open, the plaintext is in a temporary file on that workstation, so its disk must be encrypted.

#### On Windows

Do not use the `docker run` lines of this page that open a shell there: Git Bash changes the paths in them. (The line with `caddy hash-password` has no path and works in
PowerShell as it is.) The tool starts the same shell, in PowerShell, in the repository root:

```powershell
.venv\Scripts\python.exe -m deploy.aws secrets-shell
```

Docker Desktop shows every file of a Windows folder with the mode 0777, whatever `chmod` says, and our commands refuse a private key that others can read
(nobody has tried this on Windows yet). So the tool puts a copy of every key of `solace-keys` into `/run/solace/`, which is in the memory of the container and gone when
you leave the shell. `SOPS_AGE_KEY_FILE` is set already, to the copy of the environment's key.
Four things differ from the blocks of this page:

- **After every block that makes a key** (type it as it stands, with `/keys/`), type `load_keys`: it copies the new key into the memory too. After the
  first block of a new file also name the key again, because that block has named the one in `/keys/`:
  `load_keys && export SOPS_AGE_KEY_FILE=/run/solace/staging.agekey`.
- In every other block that says `/keys/` for a private key, in `SOPS_AGE_KEY_FILE` or after `--identity`, write `/run/solace/`.
- The shell has the directory in memory, `/plain`, that the recovery from a bundle needs ([Escrow](#escrow)), so do not start another one there.
- The tool always takes the key with the name of the environment. After a [re-key](#re-key-after-a-compromise), rename the files in `solace-keys`: the old
  `staging.agekey` to `staging-1.agekey`, and then `staging-2.agekey` to `staging.agekey`.

By hand it is this, after the `docker build` line above, with `solace-keys` as a folder of your user directory:

```powershell
New-Item -ItemType Directory -Force "${HOME}\solace-keys" | Out-Null
docker run --rm -it --network none --tmpfs "/plain:mode=0700" -v "${PWD}:/src" -v "${HOME}\solace-keys:/keys" solace/sops-tools bash
```

This shell copies no key and has no `load_keys`. So make the copy yourself, in `/dev/shm/`, which is in memory too:

```bash
install -m 0400 /keys/staging.agekey /dev/shm/staging.agekey
export SOPS_AGE_KEY_FILE=/dev/shm/staging.agekey
```

**Type a block that makes a key as it stands**, with `/keys/`: those are the blocks with `age-keygen -o` or `deploy.key_escrow keygen`. What is in `/dev/shm/` is gone
when you leave the shell, so a key that was written only there is lost.

Make the copy right after such a block, and at every later start of the shell. The same goes for every other private key: copy `staging-2.agekey` of a re-key and
`escrow.agekey` and `escrow.pem` of a custodian from `/keys/` to `/dev/shm/` in the same way. Then, in every other block that says `/keys/` for one of them, in
`SOPS_AGE_KEY_FILE` or after `--identity`, write `/dev/shm/`. The folder on Windows is only as safe as the workstation: encrypt its disk, and keep the folder out of OneDrive and of
every other copy.

### Escrow

Whoever loses the last copy of a key loses the data for good: no stored record and no backup can be read without
`ENCRYPTION_MASTER_KEY` and the others of `KEY_MATERIAL` (`deploy/key_ids.py`). So **two custodians**, who are not the person
who holds the environment's age key, each keep an offline copy of two keys of their own. Each custodian alone can bring
everything back, so choose them with that in mind.

| Key of a custodian | Opens | Needed when |
|---|---|---|
| age key (`escrow.agekey`) | the SOPS file of every environment, and each earlier version that was made while they were a custodian | the operator's age key is lost |
| escrow identity (`escrow.pem`) | the escrow bundles that were made for this custodian | the SOPS file is lost as well |

The owner names the custodians (X-07). Until `deploy/secrets/escrow-recipients.txt` holds their public age keys, `--check`
fails and no file can be shipped.

**1. Each custodian, once,** in the shell of the tools image on a workstation of their own ([On Windows](#on-windows)):

```bash
age-keygen -o /keys/escrow.agekey 2>/dev/null && chmod 0400 /keys/escrow.agekey && age-keygen -y /keys/escrow.agekey
python -m deploy.key_escrow keygen --identity /keys/escrow.pem --public /keys/escrow.pub.pem
```

It prints the public age key. Give that line and the file `escrow.pub.pem` to the operator in person or over a channel that
you both trust: a swapped public key would hand every secret to somebody else. Copy `escrow.agekey` and `escrow.pem` to
two offline media, put them into two places, and delete them from the workstation. Never put them into the repository.

**2. The operator** writes the public age keys into `deploy/secrets/escrow-recipients.txt`, one per line. The creation rule of
[a new file](#create-the-file-of-an-environment) takes them from there. Files that exist already get them like this, with the
environment's key in `SOPS_AGE_KEY_FILE`; do the same for each other environment, and again whenever the list changes. `sops rotate`
belongs to it: `updatekeys` alone keeps the data key, so with an earlier version of the file, somebody who was taken out of the list
could also open the new one.

```bash
ESCROW=$(tr -d '\r' < deploy/secrets/escrow-recipients.txt | grep '^age1' | paste -sd, -)
[ -n "$ESCROW" ] && sed -i "/path_regex: staging/,/^    age:/s/^    age: .*/    age: $(age-keygen -y "$SOPS_AGE_KEY_FILE"),$ESCROW/" deploy/secrets/.sops.yaml \
  && sops --config deploy/secrets/.sops.yaml updatekeys --yes deploy/secrets/staging.sops.yaml \
  && sops rotate -i deploy/secrets/staging.sops.yaml
```

The `sed` line changes the rule of this environment only: every environment keeps its own key. For the other one, type the block again in a shell with
its key and with its name. `--check` reads that file too: each environment has the custodians and exactly one other key.

**3. A bundle for each custodian,** now and **after every rotation** of a value of `KEY_MATERIAL`, also of a signing key:

```bash
for custodian in first second; do
  python -m deploy.key_escrow export --env staging --sops-file deploy/secrets/staging.sops.yaml \
    --recipient "/keys/$custodian.pub.pem" --out "/keys/staging-$custodian-$(date -u +%Y%m%dT%H%M%SZ).bundle"
done
```

`first.pub.pem` and `second.pub.pem` are the files that the custodians gave you. A bundle is encrypted, so it may travel by any way.
Each custodian keeps the new one beside the old ones. Keep an old bundle for at least 35 days, the life of a backup that needs it.

**4. Each custodian checks the bundle** before the old one goes. `key-ids.json` names the keys without holding one. The operator
sends it from the host (`/run/secrets/staging/key-ids.json`); the `manifest.json` of the newest backup does as well.

```bash
python -m deploy.key_escrow verify --bundle "$(ls /keys/staging-*.bundle | tail -n 1)" \
  --identity /keys/escrow.pem --key-ids /keys/key-ids.json
```

It must say `holds the present keys`. Otherwise it names each key that is another one; export a new bundle. Write the date and
the result into the ledger, never a value. Repeat this check once a year, with the offline copies.

With the `manifest.json` of a backup from before WS-12.13 it also says `names keys that this release no longer has`: `FERNET_FIELD_KEY`,
`FERNET_TOKEN_KEY` and `USER_SERVICE_FIELD_ENCRYPTION_KEY`. That is no fault of the bundle. They are not compared; every other key is.

**When the operator's key is lost,** a custodian renders or decrypts with their own age key in `SOPS_AGE_KEY_FILE`; nothing else
changes. Then the custodian replaces the lost key, in the shell of the tools image on their workstation, with the present
`deploy/secrets/` of the repository:

```bash
export SOPS_AGE_KEY_FILE=/keys/escrow.agekey
```

In the same shell, run the two blocks of [Re-key after a compromise](#re-key-after-a-compromise) and `--check`. They do not need the
lost key: the old public key is the first one in the `age:` line of `.sops.yaml`, and the first block replaces it there. Give
`staging-2.agekey` to the operator in person, on an offline medium, delete it and `escrow.agekey` from the workstation, and ship the
two changed files. Unless it is certain that nobody else can have the lost key, rotate every value as well: the numbered list of that
section, from its second point on.

**When the SOPS file is lost as well,** the bundle gives the key material back. Take the public age keys again from
`escrow-recipients.txt`, make a new key for the environment and a new `.sops.yaml`, as for a new file. When `.sops.yaml` is still
there, it names the lost key: run only the first block of [Re-key after a compromise](#re-key-after-a-compromise) instead, which makes
the new key and puts it in. Then open a shell of the tools image that also has a directory in memory, `/plain`. On Windows, use the shell of
[On Windows](#on-windows) instead, and give `--identity` the copy of `escrow.pem` that is in memory in the second block:

```bash
docker run --rm -it --network none --user "$(id -u):$(id -g)" \
  --tmpfs "/plain:mode=0700,uid=$(id -u),gid=$(id -g)" \
  -v "$PWD:/src" -v "$HOME/solace-keys:/keys" solace/sops-tools bash
```

```bash
python -m deploy.key_escrow recover --bundle "$(ls /keys/staging-*.bundle | tail -n 1)" \
  --identity /keys/escrow.pem --out /plain/keys.json
sops --config deploy/secrets/.sops.yaml encrypt --filename-override deploy/secrets/staging.sops.yaml \
  --input-type json --output-type yaml /plain/keys.json > deploy/secrets/staging.sops.yaml
rm -f /plain/keys.json
```

Then add every other value with `new_value` and `type_secret`, until `--check` passes, and change the
[database passwords](#database-passwords). `ENCRYPTION_KEY_ID` of the settings file must be the old one: `encryption_key_id` in the
`manifest.json` of the newest backup.

**When a custodian leaves,** they could read every value, and nobody can prove that no copy of their keys is left. So treat it like an
operator who leaves:

1. Take their line out of the list, put the new custodian's in, and do step 2 for every environment.
2. Rotate every value of every environment: the numbered list of [Re-key after a compromise](#re-key-after-a-compromise), from its
   second point on. Do it after step 2, never before: the leaver can open whatever has the old data key.
3. Do steps 3 and 4 with the custodians of the new list.
4. Take back both offline media with their `escrow.agekey`, `escrow.pem` and bundles, and see that they are destroyed. Write that into
   the ledger.

**When a custodian loses a key,** the same, unless it is certain that nobody else can have it, for example because the medium was
destroyed in front of you. Only then steps 1 to 4 of this section with a new key, without new values, are enough.

### Render on the host

[DEPLOY.md](../../infrastructure/aws-staging/DEPLOY.md), section 6, has the commands: check that the session is not
logged, put the key into a root-only 0400 file on a tmpfs, render with `SOPS_AGE_KEY_FILE`, destroy the key file with
`shred -u`, start the stack.

- **After a reboot or a recovery of the host, `/run/secrets` is empty and the containers do not start.** That is on
  purpose. Repeat the key, the render and the start.
- The Postgres certificate and its CA are valid for 365 days, and a later render keeps them:
  [Renew the Postgres certificate](#renew-the-postgres-certificate). The alert
  [PostgresCertificateExpires](alerting.md#postgrescertificateexpires) comes 30 days before the end.

### Renew the Postgres certificate

On the host, as root, with the tools image of DEPLOY.md, section 6.1. This needs no age key, so do not put one on the host.
A render after a reboot makes a new certificate anyway. Do it when [PostgresCertificateExpires](alerting.md#postgrescertificateexpires)
fires. To see the dates at any other time: `docker compose exec -T pg-backup cat /textfile/solace_certificates.prom` (seconds since 1970;
`date -u -d @<number>` shows the date).

```bash
cd /opt/solace && mountpoint /run/secrets && docker run --rm --network none --user 0 \
  -v /opt/solace:/src:ro --mount type=bind,src=/run/secrets,dst=/run/secrets \
  solace/sops-tools sh -euc '
    test -d /run/secrets/staging
    python -m scripts.db.gen_certs --out /run/secrets/staging --san postgres --force
    chmod 0400 /run/secrets/staging/server.key
  '
```

It makes a new CA too, so recreate the whole stack afterwards: [stop the services in order](deploy.md#stop-the-services-in-order), and then
start it (DEPLOY.md, section 6.5, without the build). The running containers keep the old files until then. Look at the dates again when it runs.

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

The keys that sign tokens (RS256). The private key goes from memory straight into the encrypted file. The renderer derives
the public keysets and the key id from it, so there is nothing to set in the settings file.

```bash
new_signing_key() {
  python -c 'import json, sys
from deploy.env.registry import generate_value, load_registry
if {v.source: v.format for v in load_registry()}.get(sys.argv[1]) != "pem":
    sys.exit("this is not the name of a signing key")
print(json.dumps(generate_value("pem")))' "$1" \
    | sops set --value-stdin "$FILE" "[\"$1\"]"
}
new_jwt_key() {   # the user key, planned: keeps the public half of the old one, so its tokens stay valid
  sops decrypt --output-type json "$FILE" | python -c 'import json, sys
from deploy.env.registry import derive_value
key = {"AUTH_PRIVATE_KEY_PEM": json.load(sys.stdin)["AUTH_PRIVATE_KEY_PEM"]}
print(json.dumps(derive_value("AUTH_PUBLIC_KEYS_JSON", "rsa-user-keyset", key)))' \
    | sops set --value-stdin "$FILE" '["AUTH_RETIRED_PUBLIC_KEYS_JSON"]' \
    && new_signing_key AUTH_PRIVATE_KEY_PEM
}
new_jwt_key
new_signing_key SERVICE_TOKEN_PRIVATE_KEY_PEM.safety-service
```

After a compromise of the user key **never** use `new_jwt_key`: while the old key is in `AUTH_RETIRED_PUBLIC_KEYS_JSON`,
whoever has it can sign in as any user. Take the retired keys out and replace the key. Every user then has to log in again.

```bash
if sops decrypt --output-type json "$FILE" | grep -q '"AUTH_RETIRED_PUBLIC_KEYS_JSON"'; then
  sops unset "$FILE" '["AUTH_RETIRED_PUBLIC_KEYS_JSON"]'
fi
new_signing_key AUTH_PRIVATE_KEY_PEM
```

| Secret | How | What happens |
|---|---|---|
| `REDIS_PASSWORD`, `WEAVIATE_API_KEY`, `GRAFANA_ADMIN_PASSWORD` | `new_value` | Nothing else to do. |
| `AUTH_SECRET_KEY` | `new_value` | **Revokes no token**: staging and production sign and accept nothing with it, they only ask for a value. After a leak of a service token or key, replace `SERVICE_TOKEN_PRIVATE_KEY_PEM.<service>`; to end user sessions, replace `AUTH_PRIVATE_KEY_PEM` as after a compromise. |
| `EMAIL_SMTP_USERNAME`, `EMAIL_SMTP_PASSWORD`, `BASIC_AUTH_HASH`, `ALERTMANAGER_SMTP_PASSWORD`, `SMS_AUTH_TOKEN`, `GOOGLE_OAUTH_CLIENT_SECRET` | `type_secret` | Never `new_value`: a wrong SMTP login stops every crisis page. Send a test mail afterwards. |
| `AUTH_PRIVATE_KEY_PEM` | `new_jwt_key` | Nobody has to log in again. The old public key stays in `AUTH_RETIRED_PUBLIC_KEYS_JSON` until the next rotation. **After a compromise take it out at once**: `new_signing_key AUTH_PRIVATE_KEY_PEM` and the block above. |
| `AUTH_RETIRED_PUBLIC_KEYS_JSON` | `new_jwt_key` writes it | Only the user key before the current one, and only its public half: a second rotation within 30 days, the longest session, ends the older sessions. `sops unset` it when those 30 days are over. |
| `SERVICE_TOKEN_PRIVATE_KEY_PEM.<service>` | `new_signing_key` | One of each service. After a leak of a service token or key, this is the one to replace. The whole stack starts again at the same time, so the old key needs no overlap. |
| `POSTGRES_PASSWORD`, `POSTGRES_MIGRATOR_PASSWORD`, `POSTGRES_SUPERUSER_PASSWORD` | `new_value` | Also change the database: [Database passwords](#database-passwords). |
| `ENCRYPTION_MASTER_KEY`, `ENCRYPTION_RETIRED_KEYS_JSON` | the block below | Old records stay readable through `ENCRYPTION_RETIRED_KEYS_JSON`. Never drop an old key while a record or a backup needs it. |
| `AUDIT_HMAC_KEY`, `AUDIT_HMAC_RETIRED_KEYS_JSON` | [Rotate the audit key](#rotate-the-audit-key) | Older audit rows stay verifiable through `AUDIT_HMAC_RETIRED_KEYS_JSON`. **Never change the key without it**, and do not use `new_value` alone. |
| `BACKUP_ENCRYPTION_KEY` | `new_value` | The agent takes a new base backup at the next start. **Older backups still need the old key**: keep the old version of the file in `deploy/secrets/history/`, its age key and the escrow bundles of that time for at least 35 days. A restore with the old key needs a `--target-time` before the rotation, or `--accept-loss` ([backup runbook](backup-restore.md)). |
| `ENCRYPTION_SEARCH_HASH_SALT` | **Do not change** | With a new one no stored email is found again. After a compromise the owner decides. |

**Three keys are gone since WS-12.13:** `FERNET_TOKEN_KEY`, `FERNET_FIELD_KEY` and `USER_SERVICE_FIELD_ENCRYPTION_KEY`. Nothing was
stored under them. A file that still holds them renders as before, without them, but `--check` names each one (`is no secret of a
strict environment`) and refuses the file: keep a copy of the file in `deploy/secrets/history/`, then take them out with
`sops unset "$FILE" '["FERNET_TOKEN_KEY"]'`, and so on. A release from before WS-12.13 does not start without them, so
[never go back to one](deploy.md#rollback).
The restore of an older backup needs none of them ([When the keys do not fit](backup-restore.md#when-the-keys-do-not-fit)), and a
bundle without them passes the check of [Escrow](#escrow), step 4.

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

Then set a new id, for example `ENCRYPTION_KEY_ID=k2`, in `/etc/solace/staging.env` (`production.env` on a production host), for the same start.

Finish every rotation with `--check`, a new escrow bundle for each custodian ([Escrow](#escrow), steps 3 and 4), a new checkpoint, a new shipment, a render, [the stop in order](deploy.md#stop-the-services-in-order) and `docker compose up -d --force-recreate --no-build`
with all of the stack's files (DEPLOY.md, sections 5 and 6: it builds what you shipped, before the stop, and starts it with the same `SOLACE_IMAGE_TAG`). During a restore, do not run this line; go back to the
[checklist of the backup runbook](backup-restore.md#before-the-services-start-again). Check that every service is healthy, then revoke the old value.
At that start `pg-backup` takes a new base backup, whose manifest names the new keys. Until it is complete, a restore needs the
keys of before as well; `docker compose run --rm --quiet-build backup status` tells.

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

Then finish as for every rotation (above): `--check`, a new escrow bundle for each custodian ([Escrow](#escrow), steps 3
and 4), checkpoint, shipment, render, [the stop in order](deploy.md#stop-the-services-in-order), and recreate **all services in one rollout** with
`docker compose up -d --force-recreate --no-build` and the `SOLACE_IMAGE_TAG` of the build; a service left out keeps signing with the old key. On the host, check the whole
trail; the answer must be `"ok": true`:

```bash
docker compose exec -T user-service /app/docker/entrypoint.sh python -m solace_security.audit_runtime verify
```

Add `--expect-tip SEQ:HASH` with the values that you noted before: it fails when that row was removed or changed.

**If the retired list is forgotten**, nothing refuses to start and nothing is lost, but the trail no longer verifies: the
command answers `"ok": false` with the reason `unknown_key` at the first older row, checks no row after it, and
`user-service` logs `audit_chain_verify_failed`. The alert [AuditChainVerifyFailed](alerting.md#auditchainverifyfailed) mails about
30 minutes after user-service has started, and asks you to treat it as tampering. So run the command after every rotation: it tells at once. Put the
old key back from the history copy that you made before the change, then finish as above once more, with a new escrow
bundle: the last one lacks the old key.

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
the two `COMPOSE_` variables of DEPLOY.md, section 6. `<PRESENT_TAG>` is the `SOLACE_IMAGE_TAG` of the release that you want to run
(`docker compose images` shows the one that ran): without it the last line starts an old release named `dev`. The first start replaces the database, and the services cannot reach it before
the last one, so first [stop the services in order](deploy.md#stop-the-services-in-order). They start again with the last line. During a restore, do not run
this line; go back to the [checklist of the backup runbook](backup-restore.md#before-the-services-start-again).

```bash
export SOLACE_IMAGE_TAG=<PRESENT_TAG>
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
docker compose up -d --force-recreate --no-build
```

### Re-key after a compromise

When a private key may have leaked, whoever has it can read every value of that file and of its history. So replace the
key pair, then every value. In the shell of the tools image, with the old key still in `SOPS_AGE_KEY_FILE`, or a custodian's when
the old one is lost:

```bash
age-keygen -o /keys/staging-2.agekey 2>/dev/null && chmod 0400 /keys/staging-2.agekey \
  && NEW=$(age-keygen -y /keys/staging-2.agekey) \
  && sed -i "/path_regex: staging/,/^    age:/s/^    age: [^,]*/    age: $NEW/" deploy/secrets/.sops.yaml \
  && grep -q "^    age: $NEW" deploy/secrets/.sops.yaml || echo "NOT replaced: staging-2.agekey exists already, or .sops.yaml has another form"
```

It replaces the first key of the `age:` line, where this runbook puts the environment's own key. Go on only when it prints nothing.
From then on `SOPS_AGE_KEY_FILE` is the new file wherever this runbook asks for it. At a later re-key, take the next number,
`staging-3`, in both blocks.

```bash
FILE=deploy/secrets/staging.sops.yaml
sops --config deploy/secrets/.sops.yaml updatekeys --yes "$FILE"
export SOPS_AGE_KEY_FILE=/keys/staging-2.agekey
sops rotate -i "$FILE"
```

The custodians stay in the list. When it is a custodian's key that leaked, no block of this section is needed: do step 2 of
[Escrow](#escrow) with the new list instead, for every environment, because a custodian opens them all.

1. `updatekeys` changes who can open the file, and `sops rotate` encrypts it with a new data key. Neither changes a value.
2. Now rotate every value with the table above, the PHI master key through `ENCRYPTION_RETIRED_KEYS_JSON` and the user key
   with the block for a compromise, never with `new_jwt_key`. Revoke the issued ones at their providers.
3. Make a new checkpoint, ship it, render with the new key and start the stack.
4. The owner decides about the values that cannot change, and whether the leak must be reported.
5. Destroy every copy of the old private key, as soon as nobody needs an earlier version of the file. Copies of the old
   files that others already have stay readable with the leaked key; that is why step 2 is not optional.

Do the same when an operator who had the key leaves. For a custodian: [Escrow](#escrow), "When a custodian leaves".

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
