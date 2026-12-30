# Safety Service

Screens every message for a crisis, and records each HIGH or CRITICAL one so that a clinician is paged. It does not contact anybody
itself: notification-service pages. The orchestrator calls it for every message, beside its own screen with the same word list.

The clinical rules, thresholds and texts, with the open questions for the clinician, are in
[docs/CLINICAL-VALIDATION.md](../../docs/CLINICAL-VALIDATION.md), sections 3 and 11. No clinician has signed them yet.

## How a message is judged

`CrisisDetector` (`src/domain/crisis_detector.py`) takes the highest level that any of these signals reports. A signal can only raise the
level, never lower it.

| Signal | What it is |
|---|---|
| Lexicon | The crisis word list of the shared package `solace_clinical`. It always runs and decides on its own |
| LLM | `src/ml/llm_assessor.py`, asked when an LLM is configured and allowed and the lexicon is below CRITICAL. Without an answer the other signals stand, and the check is marked `safety_llm_unavailable` |
| Recent crisis | The crisis watch: 30 minutes after a HIGH or CRITICAL message of the same user |
| Context | A therapy technique that the level forbids. No caller sends one today |
| Trajectory | Many negative words, or several levels at LOW and above, in the last messages of a user who is ELEVATED |

From ELEVATED on the answer has the crisis resources. A message is recorded as an escalation, and pages, at HIGH and CRITICAL only. No
setting switches that off.

- **The record and its events** are written in one transaction (Postgres and the outbox). When the database is not available, the
  caller still gets the answer at once, and the record is tried again in memory until it succeeds. A crash loses what waits.
- **The history of a user** (levels, a time and a count, never a text) is stored in the database, so the crisis watch goes on after a
  restart.

`src/ml/keyword_detector.py`, `src/ml/pattern_matcher.py`, `src/ml/sentiment_analyzer.py`, `src/ml/contraindication.py` and `src/db/contraindication_db.py`
are older code. No route calls these modules; their removal waits for the owner (WS-12.13).

## Routes

Inside the network only: the edge does not publish them, and no user token opens them. Each needs a service token with the permission
in the table.

| Route | Permission | What it does |
|---|---|---|
| `POST /api/v1/safety/check` | `service:read:safety` | Judges one message. Records and pages at HIGH and CRITICAL |
| `POST /api/v1/safety/detect-crisis` | `service:read:safety` | Judges one text and stores nothing. It pages nobody |
| `POST /api/v1/safety/assess` | `service:read:safety` | Judges up to 100 messages and stores nothing. It pages nobody |
| `POST /api/v1/safety/filter-output` | `service:read:safety` | Checks a reply, and adds the resources from ELEVATED on |
| `GET /api/v1/safety/resources` | `service:read:safety` | The crisis resources (en-US) |
| `GET /api/v1/safety/status` | `service:read:safety` | Counters of this process |
| `POST /api/v1/safety/escalate` | `service:escalate` | Records an escalation by hand. It pages at HIGH and CRITICAL only, by its level or by `priority_override`, which can only raise; a lower one is only listed in the monitoring summary. No service of the product calls it, and no person can |

A text of `/check`, `/detect-crisis` and `/assess` has at most 10000 characters. A longer one is refused and not cut, because the
unread part could be the crisis. `/filter-output` has no such limit.

Every other route that takes a person's id writes an audit row; `/filter-output` writes none. It takes the level from the caller and
reads no record of the person. Its log line has the person's id at every call, and its event when it changes a reply.

```http
POST /api/v1/safety/check
Authorization: Bearer <service token>
X-Turn-ID: <id of the chat turn>

{
  "user_id": "00000000-0000-4000-8000-000000000001",
  "session_id": "00000000-0000-4000-8000-000000000002",
  "content": "I had a long week at work",
  "check_type": "pre_check"
}
```

The answer has `level` (with the older name `crisis_level`), `risk_score`, `categories` (codes, never words of the message), `resources`,
`requires_escalation`, `in_crisis_watch` and `degraded`.

```http
POST /api/v1/safety/detect-crisis

{
  "user_id": "00000000-0000-4000-8000-000000000001",
  "content": "I had a long week at work"
}
```

```http
POST /api/v1/safety/escalate

{
  "user_id": "00000000-0000-4000-8000-000000000001",
  "crisis_level": "HIGH",
  "reason": "a clinician asked for it"
}
```

`/escalate` answers 201 only when the escalation is stored. A 201 below HIGH pages nobody. A 503 means that nobody knows whether it was
stored: contact the clinician directly. The text of `reason` is not stored, and no page shows it; the same holds for `context` and
`risk_factors`.

`/live`, `/ready`, `/health` and `/metrics` come from the shared runtime.

## Events

On the topic `solace.safety`, through the outbox. They carry ids, levels and codes, never a text.

- `safety.crisis.detected`: a HIGH or CRITICAL message. notification-service pages for it
- `safety.escalation.triggered`: the escalation record beside it, or one made by hand
- `safety.assessment.completed`: a check at ELEVATED or above that pages nobody, for the monitoring summary, and other checks for the figures
- `safety.output.filtered`: a reply that `/filter-output` changed

When an account is deleted, the service deletes its data about the person on the event of user-service; the escalation records stay,
under a pseudonym (D-24); the audit trail still ties a paged one to the account.
[docs/KNOWN-LIMITATIONS.md](../../docs/KNOWN-LIMITATIONS.md) 2.8 has everything that stays.

## Settings

[deploy/env/env-contract.yaml](../../deploy/env/env-contract.yaml) has all of them, with the defaults and what staging and production require.

- `SAFETY_ENVIRONMENT`: always the same as `ENVIRONMENT`; staging and production are strict
- `SAFETY_PORT`: 8002
- `POSTGRES_HOST`, `POSTGRES_PASSWORD`: with the other `POSTGRES_*`, the shared database
- `REDIS_URL`: for the shared runtime
- `KAFKA_BOOTSTRAP_SERVERS`: the broker. Staging and production refuse to start without it
- `CRISIS_WATCH_SECONDS`: length of the crisis watch (default 1800)
- `LLM_PHI_EGRESS_APPROVED`: without `true` no LLM is asked in staging and production
- `LLM_ASSESSOR_TIMEOUT_SECONDS`, `LLM_ASSESSOR_MAX_TOKENS`: limits of the LLM signal
- `SAFETY_SERVICE_MAX_TRACKED_USERS`, `SAFETY_SERVICE_STATE_TTL_SECONDS`: how much is kept in memory

## Metrics

At `/metrics`, in the names of the shared runtime:

- `solace_crisis_detected_total`: detected crises, by source and level
- `solace_llm_fallback_total`: checks that the LLM did not answer, by reason
- `solace_event_publish_failures_total`: events that could not be stored; the alerts read it
- `solace_audit_write_failures_total`: audit rows that could not be stored
- `solace_http_requests_total`, `solace_http_request_duration_seconds`: the requests

What to do when one of them raises an alert: [docs/runbooks/alerting.md](../../docs/runbooks/alerting.md).

## Running and testing

The service runs in its image (`docker compose up -d --build safety-service`), with the database, Redis and Kafka of the stack. The tests, from
the root of the repository:

```bash
export PYTHONPATH="$PWD:$PWD/src" ENVIRONMENT=test TELEMETRY_ENABLED=false
.venv/bin/python -m pytest services/safety_service/tests -o "addopts=" -p no:logging -q
```

A change to what screens at which level needs the phrase set too: `tests/clinical`.
