# Staging Bring-Up Runbook

Purpose: stand up the full Solace-AI stack on a staging host so the infra-gated work
(Stage 3 in `docs/REMAINING-WORK-PLAN.md`) can be verified: live image builds, crisis E2E,
RLS + GDPR erasure on real Postgres, the LangGraph checkpointer fix, OAuth/WS, perf smoke.

Grounded in the B.1/B.2 work: repo-root Docker build contexts, `docker-compose.yml` +
`docker-compose.prod.yml`, the required-secret guards and the SOPS render (D-07).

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
# the id of the master key in the SOPS file; it changes with a rotation (docs/runbooks/secrets.md)
ENCRYPTION_KEY_ID=k1
```

Check the file with `python -m deploy.env.scan_env_file /etc/solace/staging.env`. It exits 1 while a secret has a value,
a line cannot be read or a `REPLACE_AT_DEPLOY` is left. A login for the alert relay needs both
`ALERTMANAGER_SMTP_USERNAME` here and the secret `ALERTMANAGER_SMTP_PASSWORD`. Google sign-in needs `GOOGLE_OAUTH_CLIENT_ID`,
`GOOGLE_OAUTH_REDIRECT_URI` and `OAUTH_ALLOWED_REDIRECT_ORIGINS` here and the secret `GOOGLE_OAUTH_CLIENT_SECRET`.

## 2. (Optional now / required for prod) RS256 JWT keys
The default is HS256 and works out of the box. For RS256, use `new_jwt_key` of `docs/runbooks/secrets.md` ("Rotate a
secret") on the operator's workstation. It puts the secret `AUTH_PRIVATE_KEY_PEM` into the SOPS file and shows the three
lines for the settings file: `AUTH_ALGORITHM=RS256`, `AUTH_ACTIVE_KID` and `AUTH_PUBLIC_KEYS_JSON`.

## 3. Build + start the stack
In a root shell, in the repository root:
```bash
export COMPOSE_ENV_FILES=/etc/solace/staging.env
export COMPOSE_FILE=docker-compose.yml:docker-compose.prod.yml:docker-compose.observability.yml
docker compose build
docker compose up -d --force-recreate   # also after every render: a plain `up -d` keeps the old secrets
```

For a plain internal test without TLS, the dev compose file works too (`docker compose up -d --build` without the two
exports). Its Caddy serves http://api.localhost:8088 and http://auth.localhost:8088 on 127.0.0.1 only. Its secrets are
public dev-only defaults or lines of a dev `.env`. There, and only there, the hash for Grafana and Jaeger is an env line
and needs single quotes (MVP-117), because compose reads each `$` of an unquoted hash as a variable:

```
BASIC_AUTH_HASH='<caddy hash-password output>'
```

## 4. Migrations
The `migrate` job applies them at every start, before the services, as `solace_migrator`. By hand:
```bash
docker compose run --rm migrate
docker compose logs migrate
```

## 5. Health checks
In strict only Caddy publishes ports, so look at the containers: every service must be `healthy` and `migrate` must show
`Exited (0)`.
```bash
docker compose ps -a
```
In dev the services also answer on 127.0.0.1:
```bash
# 8000 orchestrator, 8001 user, 8002 safety, 8003 notification, 8004 diagnosis, 8005 memory, 8006 therapy,
# 8007 personality, 8009 analytics; config_service (8008) is frozen and not in compose (D-19)
for p in 8000 8001 8002 8003 8004 8005 8006 8007 8009; do
  printf "port %s: " "$p"; curl -fsS "http://localhost:$p/ready" || echo "DOWN"; echo
done
```

## 6. Hand back to me — what I then drive (Stage 3)
Once the stack is green, tell me and I will:
1. Verify all 10 images built (REV-10/11) + fix any build gaps.
2. Run the crisis E2E on real PG/Redis/Kafka/Weaviate.
3. **Verify RLS** (a query as user A cannot see user B's rows once the GUC is set) and **GDPR erasure** across PG/Redis/Weaviate.
4. Fix + verify the **orchestrator LangGraph checkpointer** (`AsyncPostgresSaver.setup()` needs live PG).
5. OAuth live endpoints + WS reconnect replay; distributed rate-limit + G6 perf smoke.
6. Add the real CI docker-build + integration gates.

## Known gotchas
- **Daemon must be up** — earlier work hit `npipe ... dockerDesktopLinuxEngine` when Docker Desktop wasn't running.
- **`ENVIRONMENT` must be set** in the container env or SSL/audit-HMAC/encryption fail-loud gates behave inconsistently (REV-32). The prod override takes it from `/etc/solace/staging.env` and refuses any value but `staging` and `production`.
- First build is slow (Python wheels incl. langgraph/weaviate); subsequent builds cache via Docker / GHCR.
- PostgreSQL TLS in strict environments uses `verify-full` with root CA certificates generated via `python -m scripts.db.gen_certs --out /run/secrets/staging --san postgres` (D-15). A render keeps them; a reboot does not.
- CI/CD container images can be built/pulled via GitHub Container Registry (`ghcr.io/${OWNER}/solace-<service>`) using `.github/workflows/cd.yml`.
