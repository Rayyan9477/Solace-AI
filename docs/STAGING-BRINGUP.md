# Staging Bring-Up Runbook

Purpose: stand up the full Solace-AI stack on a strict single host (staging or production).

It rests on `docker-compose.yml` + `docker-compose.prod.yml`, the required-secret guards and the SOPS render (D-07).

---

## 0. Prerequisites (on the staging host)
- Docker Engine + Docker Compose v2 running (`docker info` must succeed — the daemon, not just the CLI).
- The repo checked out. ~8 GB RAM free (personality/diagnosis/orchestrator are the heavy ones).
- Outbound network for base images + Python wheels on first build.

## 1. Secrets and settings

On the AWS staging host follow `infrastructure/aws-staging/DEPLOY.md`, sections 5 and 6: it has every command. This
section says what the stack needs on any strict host. The two kinds of values are kept apart:

- **Secrets** come from the environment's encrypted file `deploy/secrets/staging.sops.yaml`.
  `python -m deploy.render_secrets` writes them into the root-only tmpfs `/run/secrets/staging`, one 0400 file per secret,
  and `python -m scripts.db.gen_certs` adds the Postgres TLS files. Creating, rotating and re-keying the file:
  `docs/runbooks/secrets.md`. Never write a secret into an env file: strict ignores it there.
- **Settings** that are no secret go into `/etc/solace/staging.env` (root, mode 0600). Every other setting has a safe
  strict default; `.env.example` explains them all. Do not copy that file: it shows the development defaults.

```
ENVIRONMENT=staging
SOLACE_SECRETS_DIR=/run/secrets/staging
DOMAIN=REPLACE_AT_DEPLOY
CADDY_ADMIN_EMAIL=REPLACE_AT_DEPLOY
# browser origins, separated by commas; never * or null (MVP-225)
CORS_ALLOWED_ORIGINS=https://REPLACE_AT_DEPLOY
USER_SERVICE_FRONTEND_URL=https://REPLACE_AT_DEPLOY
# crisis pages: the relay, the sender and the mailbox that a clinician watches when nobody else is on call
EMAIL_SMTP_HOST=REPLACE_AT_DEPLOY
EMAIL_SMTP_PORT=587
EMAIL_SMTP_TLS_MODE=starttls
EMAIL_FROM_EMAIL=REPLACE_AT_DEPLOY
NOTIFICATION_FALLBACK_ONCALL_EMAIL=REPLACE_AT_DEPLOY
# alert mails, through another provider than EMAIL_SMTP_HOST (docs/runbooks/alerting.md)
ALERTMANAGER_EMAIL_TO=REPLACE_AT_DEPLOY
ALERTMANAGER_EMAIL_FROM=REPLACE_AT_DEPLOY
ALERTMANAGER_SMTP_SMARTHOST=REPLACE_AT_DEPLOY:587
ALERTMANAGER_SMTP_USERNAME=
# DEPLOY.md, section 0.4; an empty value keeps the LLM off
BEDROCK_MODEL_ID=REPLACE_AT_DEPLOY_FROM_LIST_FOUNDATION_MODELS
LLM_PHI_EGRESS_APPROVED=false
# an existing directory for the encrypted backups, best inside an external volume (docs/runbooks/backup-restore.md)
BACKUP_TARGET_DIR=/mnt/solace-backup/postgres
# the id of the master key in the SOPS file; it changes with a rotation (docs/runbooks/secrets.md)
ENCRYPTION_KEY_ID=k1
```

Check the file with `python -m deploy.env.scan_env_file /etc/solace/staging.env`. It exits 1 while a secret has a value,
a line cannot be read or a `REPLACE_AT_DEPLOY` is left. A login for the alert relay needs both
`ALERTMANAGER_SMTP_USERNAME` here and the secret `ALERTMANAGER_SMTP_PASSWORD`. Google sign-in needs `GOOGLE_OAUTH_CLIENT_ID`,
`GOOGLE_OAUTH_REDIRECT_URI` and `OAUTH_ALLOWED_REDIRECT_ORIGINS` here and the secret `GOOGLE_OAUTH_CLIENT_SECRET`.

## 2. RS256 signing keys
Strict signs user tokens with RS256 only; there is nothing to set. The ten signing keys (`AUTH_PRIVATE_KEY_PEM` of
user-service and one `SERVICE_TOKEN_PRIVATE_KEY_PEM.<service>` of each service) are made together with the other secrets of
the SOPS file, and `python -m deploy.render_secrets` derives the public keysets from them. A file from before they existed
needs `new_signing_key` once for each of the ten; `--check` names the missing ones. Commands: `docs/runbooks/secrets.md`,
"Create the file of an environment" and "Rotate a secret". The first start on RS256 ends every earlier session: all users
have to log in again.

## 3. Build + start the stack
**When the stack runs already, build, then [stop the services in order](runbooks/deploy.md#stop-the-services-in-order), and only
then start**, after a render too. The start alone stops the database before the services, and a crisis of that moment would be lost.

In a root shell, in the repository root:
```bash
export COMPOSE_ENV_FILES=/etc/solace/staging.env
export COMPOSE_FILE=docker-compose.yml:docker-compose.prod.yml:docker-compose.observability.yml:docker-compose.backup.yml
docker compose build
docker compose up -d --force-recreate --no-build   # after a render too: a plain `up -d` keeps the old secrets
```

For a plain internal test without TLS, the dev compose file works too (`docker compose up -d --build` without the two
exports). Its Caddy serves http://api.localhost:8088 and http://auth.localhost:8088 on 127.0.0.1 only. Its secrets are
public dev-only defaults or lines of a dev `.env`. There, and only there, the hash for Grafana and Jaeger is an env line
and needs single quotes (MVP-117), because compose reads each `$` of an unquoted hash as a variable:

```
BASIC_AUTH_HASH='<caddy hash-password output>'
```

## 3a. The LLM (D-04)
Staging and production use Amazon Bedrock only: `LLM_PROVIDER=bedrock` is a fixed value of `docker-compose.prod.yml`, and no
line of a settings file changes it. There is no Portkey key and no provider key to set. The host signs its calls with its
instance role; never put AWS keys into a file.

- `BEDROCK_REGION` is `us-east-1` unless the settings file says otherwise.
- `BEDROCK_MODEL_ID` is never guessed. Choose it from what the account offers, and use the inference profile when the model
  needs one (`infrastructure/aws-staging/DEPLOY.md`, sections 0.3 and 0.4, also has the ARNs that the role may invoke):

  ```bash
  aws bedrock list-foundation-models --region us-east-1 --query "modelSummaries[].modelId"
  aws bedrock list-inference-profiles --region us-east-1 --query "inferenceProfileSummaries[].inferenceProfileId"
  ```
- `LLM_PHI_EGRESS_APPROVED` stays `false` until the owner turns it on. The AWS BAA is accepted in AWS Artifact and recorded
  (`docs/mvp/OPEN-ITEMS.md`, X-02); turning the models on for real users is a separate decision of the owner
  ([readiness review](release/PRR.md)). While it is `false` or the model id is empty, the replies use no model.

## 4. Migrations
The `migrate` job applies them at every start, before the services, as `solace_migrator`. By hand:
```bash
docker compose run --rm --quiet-build migrate
docker compose logs migrate
```

## 5. Health checks
In strict only Caddy publishes ports, so look at the containers: every service must be `healthy` and `migrate` must show
`Exited (0)`.
```bash
docker compose ps -a
```
To read what a service says about its dependencies, ask it inside its container, with the two exports of section 3:
```bash
docker compose exec orchestrator-service python -c "import urllib.request; print(urllib.request.urlopen('http://127.0.0.1:8000/ready', timeout=5).read().decode())"
```
The ports of the services are 8000 orchestrator, 8001 user, 8002 safety, 8003 notification, 8004 diagnosis, 8005 memory,
8006 therapy, 8007 personality and 8009 analytics. config_service (8008) is frozen and not in compose (D-19). A service that
is not ready answers `/ready` with an error status, which Python shows as `HTTPError`.

An external uptime monitor asks `/live` at `https://api.<DOMAIN>` and `https://auth.<DOMAIN>`: at the edge `/ready` and
`/health` are 404 on purpose, because their answers name the dependencies.

## 6. When the stack is green
- Alerts: send the test alert and check the mail ([alerting runbook](runbooks/alerting.md)).
- Backups: `docker compose run --rm --quiet-build backup status`, then a restore drill ([backup runbook](runbooks/backup-restore.md)).
- Clinicians and the on-call list: [clinician onboarding](runbooks/clinician-onboarding.md). Without them a crisis page goes to
  the fallback mailbox only.
- Who may register: admit the addresses of the pilot ([clinician onboarding, step 5](runbooks/clinician-onboarding.md#5-admit-the-people-of-the-pilot)).
  Without that nobody gets an account.
- Upgrade, rollback, teardown and the release gate: [deploy runbook](runbooks/deploy.md).
- Before real users: [readiness review](release/PRR.md).

## Known gotchas
- **Daemon must be up**: `docker info` must answer before compose does anything.
- **`ENVIRONMENT` is exactly `staging` or `production`.** The strict overlay takes it from the settings file and refuses any
  other value, and a service does not start when its own environment and `ENVIRONMENT` disagree about being strict.
- **`CORS_ALLOWED_ORIGINS` lists `https` origins that are not `localhost`** (and `USER_SERVICE_FRONTEND_URL` is `https` too).
  A service refuses to start on anything else.
- First build is slow (Python wheels); later builds use the cache.
- PostgreSQL TLS in strict environments uses `verify-full` with the root certificate made by `python -m scripts.db.gen_certs --out /run/secrets/staging --san postgres` (D-15). A render keeps it; a reboot does not.
