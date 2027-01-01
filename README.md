# Solace-AI

Solace-AI is the backend of a mental-health AI companion: FastAPI services on Python 3.12 that answer chat messages,
screen every message for crisis and page a clinician. It is being prepared for a small, controlled pilot. It is **not** a
medical device, gives no diagnosis to a user and does not replace a clinician. What it does not do yet:
[known limitations](docs/KNOWN-LIMITATIONS.md). What has to be true before real users: [readiness review](docs/release/PRR.md).
Until then only synthetic data.

This repository has no web or mobile app. The API that an app calls is in [API-HANDOFF.md](docs/API-HANDOFF.md).

## Services

| Folder in `services/` | What it does |
|---|---|
| `orchestrator_service` | The chat API (REST and WebSocket); runs each turn: crisis screen first, then the other services |
| `user-service` | Accounts, sign-in (tokens, Google, MFA), consent, erasure, clinician roster |
| `safety_service` | Crisis detection, escalation records, output filter |
| `notification-service` | Pages the on-call clinicians by mail (SMS optional, off) and takes the acknowledgement |
| `diagnosis_service` | Symptoms and a provisional differential; the user sees no label |
| `therapy_service` | Therapy sessions, techniques, treatment plan |
| `memory_service` | What a user said before, for the next turns |
| `personality_service` | Communication style |
| `analytics-service` | Counts for staff |
| `config_service` | Frozen (D-19); not in compose |

Shared packages in `src/`: `solace_clinical` (crisis word list, screen and resources), `solace_common`, `solace_events`
(Kafka events and the transactional outbox), `solace_infrastructure` (service runtime, database, health),
`solace_security` (tokens, encryption of health data, row rules, audit) and `solace_testing`.

Data: PostgreSQL with forced row level security, Redis, Kafka. Weaviate is opt-in in development and refused in staging
and production. The LLM route in staging and production is Amazon Bedrock only.

## Development quickstart

Needs Python 3.12 and Docker with Compose v2.

1. The environment of the tools and tests, from the hash-pinned lock:

   ```bash
   python -m pip install "uv==0.8.2"
   python -m venv .venv && source .venv/bin/activate
   uv pip sync --require-hashes requirements-dev.lock
   ```

   In PowerShell `source` and `&&` do not work: type the first block of `infrastructure/aws-staging/DEPLOY.md`, "The order for the owner".

2. The stack boots on public, dev-only secrets, with no `.env`. To use your own secrets instead, do this once first
   ([secrets runbook](docs/runbooks/secrets.md)):

   ```bash
   python -m deploy.env.generate_dev_env
   docker compose down -v     # only when the stack ran before: its database holds the old passwords
   ```

   Then add this line to `.env` in an editor (on Windows with `;` in place of `:`):

   ```
   COMPOSE_FILE=docker-compose.yml:docker-compose.secrets.yml
   ```

   After you change a secret, run `docker compose up -d --force-recreate`: a plain `up -d` keeps the old value.

3. Start:

   ```bash
   docker compose up -d --build
   docker compose ps -a
   ```

   The `migrate` job applies the database migrations before the services start. Every service must be `healthy`.
   After a reboot of your machine run `docker compose restart`: in development a service that came up before Postgres goes on
   without it and answers 503 on `/ready` (staging and production refuse to start, and are started again).

4. Call it through the development edge: chat at `http://api.localhost:8088`, sign-in at `http://auth.localhost:8088`
   (both on 127.0.0.1 only). The edge does not forward `/ready`, `/health`, `/metrics` or the API docs.

Settings are listed in [`.env.example`](.env.example), which is rendered from
[`deploy/env/env-contract.yaml`](deploy/env/env-contract.yaml); do not edit it by hand.

## Tests

One process for each suite, at most four at a time:

```bash
python scripts/ci/run_suites.py --tier unit
python scripts/ci/run_suites.py --tier realinfra --require-realinfra    # needs Docker
python scripts/ci/run_suites.py --tier e2e --profile dev                # needs Docker; also --profile strict
python scripts/ci/secret_scan.py
```

A single file:

```bash
PYTHONPATH="$PWD:$PWD/src" ENVIRONMENT=test python -m pytest <path> -o "addopts=" -p no:logging -q
```

The realinfra tier includes the container tests of `tests/deploy`, `tests/bootstrap` and `tests/solace_testing`, among its other
directories. With `--require-realinfra` a run without Docker fails.

## Where to read

- Running it: [deploy](docs/runbooks/deploy.md), [staging bring-up](docs/STAGING-BRINGUP.md),
  [secrets](docs/runbooks/secrets.md), [backup and restore](docs/runbooks/backup-restore.md),
  [alerting](docs/runbooks/alerting.md), [crisis escalation](docs/runbooks/crisis-escalation.md),
  [clinician onboarding](docs/runbooks/clinician-onboarding.md)
- Clinical values and who signs them: [CLINICAL-VALIDATION.md](docs/CLINICAL-VALIDATION.md)
- Findings: [issue register](docs/MVP-ISSUE-REGISTER.md); program state: [MVP hub](docs/mvp/README.md)
- Design intent, not the state of the code: [system design](system-design/README.md),
  [design summary](docs/SYSTEM-DESIGN-SUMMARY.md)
- The earlier product overview: [PRODUCT-OVERVIEW.md](docs/PRODUCT-OVERVIEW.md)

[License](LICENSE).
