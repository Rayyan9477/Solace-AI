# Solace-AI: instructions for Claude Code (local and cloud sessions)

Solace-AI is a mental-health AI companion backend. It has 10 FastAPI microservices: orchestrator, user, safety, notification, diagnosis, memory, therapy, personality, config (frozen by D-19) and analytics. The stack is Python 3.12, LangGraph, Kafka with a transactional outbox, PostgreSQL with FORCE row level security, Redis, optional Weaviate and ClickHouse. It uses structlog, Pydantic and async throughout.

Shared packages live in `src/`: `solace_clinical` (crisis lexicon and screen; safety, orchestrator, diagnosis and notification use it), `solace_common`, `solace_events`, `solace_security`, `solace_infrastructure` (including the IF-01 runtime) and `solace_testing`. The services live in `services/`.

## Standing rules (owner-set, binding)

- **TDD:** write a real failing test (RED) for every change, then GREEN, then the regression. Verify before you claim done, and paste the evidence.
- **PHI and secrets:**
  - Cloud sessions are not HIPAA-eligible. Never put real patient data, production data or production credentials in a cloud session. Synthetic and test data only.
  - Never open, print or commit `.env` files or secret values. Log names only.
  - Use the AWS Secrets Manager pattern (`{{resolve:secretsmanager:...}}` with `asm-exec`); never call `get-secret-value`.
- **AWS:**
  - Prefer IaC (CDK or CloudFormation).
  - No em dashes in AWS resource names or descriptions.
  - AWS work (staging, HA/DR) runs from the owner's machine, not a cloud session, because cloud sessions have no AWS credentials.
- **Security fails closed:** strict environments (staging, production) refuse to start on unsafe settings. Dev and test must boot with the compose defaults.
- **Edits:** keep to a task's declared files, and match the surrounding code's style.
- **Git:**
  - The program's work and this kit live on `main` (PRs #6, #7 and #8 are merged; the old branches `mvp-remediation`, `w0-barrier` and `w1-crisis-path` are gone from origin). Cloud sessions start from `main` and work on the session's branch, or the branch the owner names.
  - Commit and push at most once an hour (owner rule, 2026-12-23; every two hours is fine too; at once only for something urgent). Put everything that is ready in one commit, with messages such as `WS-12.1: fix round 2 (...)`. Run `docs/mvp/exec-state/tools/cloud/controller/save-state.sh` first: it saves the unfinished work of every lane as a patch in `docs/mvp/exec-state/wip/`, so nothing is lost if the cloud VM is reclaimed.
  - A small Haiku agent keeps the record while the others work: `docs/mvp/exec-state/HANDOVER.md` (read it first in a new session), "Current state" in `docs/mvp/README.md` and `docs/mvp/LOG.md`. Tell it after every batch what changed.
  - Never force-push, never delete branches, and never push to `main` without the owner.
- **First step in a cloud session:** if `.venv/bin/python` is missing, run `bash scripts/cloud/setup.sh` (about 3-5 minutes). It builds the Python 3.12 venv from the hash-pinned locks.

## How to run tests

Run at most four pytest processes at a time, each service suite in its own process; more than that stalls.

```bash
export PYTHONPATH="$PWD:$PWD/src" ENVIRONMENT=test TELEMETRY_ENABLED=false
.venv/bin/python -m pytest <path> -o "addopts=" -p no:logging -q
```

- Real-infrastructure tests (Postgres, Kafka or Redis in Docker) run with `SOLACE_REQUIRE_REALINFRA=1`.
- Remove images by tag (`docker rmi <tag>`, never `-f <id>`), and leave no containers or volumes behind.
- `.venv/bin/python scripts/ci/run_suites.py --tier unit` runs every unit suite, one process each (about 5 minutes).
- Known baseline red (W1 entry baseline of 2026-12-01, `docs/mvp/exec-state/reports/W1-entry-baseline.md`; WS-03.F2, WS-01.F5 and WS-12.6 cleared the others). Any other red is a regression: fix it, or log a Ruling before you list it here.
  - 4 cases in `tests/migrations` (TLS against a real Postgres): red only when Docker is off, so start Docker before you read them as a failure.
- `main` is red in CI and has no branch protection, so compare failures with this list by test name. The E2E job runs only on manual dispatch.

## The MVP remediation program (current work)

- **Plan:** `docs/superpowers/plans/2026-10-18-mvp-remediation.md`, with 18 workstream plans in `docs/superpowers/plans/2026-10-18-mvp-remediation/`. There are 337 tasks in waves W0 to W5 (`TRACKER.md` has the live count).
- **Tracking:**
  - `docs/mvp/TRACKER.md` holds task statuses. Update it with `python docs/mvp/tools/mvp_docs.py set WS-NN.K <status> --note "..."`.
  - Also see `docs/mvp/README.md`, `DECISIONS.md`, `OPEN-ITEMS.md` and `LOG.md`.
- **Execution state** (`docs/mvp/exec-state/`):
  - `ledger/progress.md`: every task start and completion, every ruling and every checkpoint.
  - `ledger/handoffs.md`: pending hand-offs; tick each one when you dispatch it.
  - `ledger/agents.md`: historical agent ids.
  - `briefs/`, `reports/` and `reviews/` (`batch*.json` hold review results).
  - `snapshots/snapshots.log`: checkpoint tree ids.
  - `plan/` holds the schedule DAG.
- **State:** `docs/mvp/exec-state/HANDOVER.md` has the live state, the unfinished lanes and how to resume. The branch is `claude/sleepy-bell-1va8qc`, not merged; `main` is still at `1a720d3`.
  - W0 to W3 are done and on the branch (2026-12-25; barrier log in `docs/mvp/TRACKER.md`): the strict live run of the joined tree passed with no expected failure. The audit rows that were missing at the barrier (14 routes or cases; WS-13.F5, WS-11.F4) are landed (`f34d8ec`), and a second sweep of 143 routes found no important gap.
  - The clean-up of W1 to W3 is on the branch too (2026-12-26): the last audit rows, the follow-ups, all seven important findings of the bug round (`reviews/w1-w3-bug-round-2026-12-25.json`) and word list 1.1 (WS-12.F5). Testing round: 747 test files with containers; live: 169 of 169 in strict and dev. The last findings of WS-12.F5 (one important: negated forms of SI-NO-REASON; the rest minor) follow as an increment.
  - W4 is done and on the branch (2026-12-27), and with it every finished W5 task: final strict live run 61 of 61 and the crisis parts once more on the landed tree 18 of 18, the last testing round with containers, and a check that nothing of W1 to W3 was lost. It fixed one more bug of W1 to W3: a service whose Kafka client died at a boot of the broker polled it for ever (WS-06.F9).
  - W5 is on the branch (2026-12-27) with the bug round over W4 and W5 (`reviews/w4-w5-bug-round-2026-12-27.json`: WS-18.F2, WS-13.F9, WS-03.F7, WS-15.F5 and their follow-ups WS-08.F4, WS-08.F5, WS-15.F6), the word list increment (WS-12.F5) and the coverage floors (WS-01.11, `pyproject.toml`). Last checks on the final tree: live 166 of 166, all container groups, all unit suites.
  - Final round after W5 is on the branch (2026-12-30): completeness audit over 398 tasks, critical bug hunt and AWS groundwork (`reviews/final-round/`), all 22 fix lanes. Last checks on the joined tree: unit suites 54,935 passed with coverage 88.7 and every floor, container groups about 6,200, live strict 149 and dev 92, no product fault. The last lane, WS-12.F8 (ages in other spellings in the crisis word list), landed on 2026-12-31 with the fixes from the first release-gate rehearsal. Every patch in `wip/` and `pending/` has landed; the first block of `HANDOVER.md` has the rest.
  - The unused code, settings and packages are deleted (2027-01-01, WS-12.13 with the removal half of WS-03.15, on the owner's word of 2026-12-31); all tests and both live runs again on that tree. What was unused but not on the owner's list is named in `reports/WS-12.13-report.md`.
  - Left of W5, for the owner: the release gate on AWS (WS-05.19, waits for X-01 and X-07).
  - Release therapy-service before or together with the orchestrator, memory-service together with the orchestrator, and analytics together with user-service. Release notification-service together with `docker-compose.prod.yml` and the Caddyfile (the clinicians' page needs the new edge rules, and strict needs `CORS_ALLOWED_ORIGINS`).
  - Lessons: the merge groups of a lane that names a shared table or adds a CRITICAL log line include `tests/solace_events`, `tests/solace_security` and `tests/bootstrap`.
  - Owner gates: X-15 (clinician for lexicon v1) before W1 clinical sign-off; X-04, X-05, X-14.
  - Work is committed on branches and merged through PRs (D-17 superseded); never merge or push to `main` without the owner.
- **Tools** (cross-platform, in `docs/mvp/exec-state/tools/`):
  - `mvp_exec.py` with the subcommands `checkpoint`, `review-package`, `extract-brief`, `ledger` and `handoff`;
  - `pick_ready.py`: the dependency-ready tasks and their mutex conflicts;
  - `review-wf.js` and `review-batch-wf.js`: review workflows;
  - `w1-phase-wf.js`: the W1 phase workflow (makes no git writes), with `build_w1_schedule.py` for its schedule and `append_commit_cmds.py` for the owner's commit script;
  - `restore_from_tree.py`: restores files from a checkpoint tree (controller only);
  - `cloud/`: the scripts for running several tasks at once in a cloud session, and for building the service images there (see its README).

### Execution protocol (how the controller works)

1. **Picking tasks:** pick dependency-ready tasks with `pick_ready.py`, and run at most 6 implementers at once. Tasks that share mutex keys (files or suites) never run together. A lane in review may overlap only on a suite key, never on files.
2. **Dispatching:**
   - Each implementer is a subagent. It receives the brief (`extract-brief`), plus the common phase-B rules in `docs/mvp/exec-state/briefs/phaseB-common.md` for service tasks.
   - Implementers edit declared files only, make no git writes, spawn no subagents, show a real RED, checkpoint, and write `reports/<task>-report.md`.
   - Models: Opus for safety-critical and security-critical design, Sonnet for standard work, Haiku for docs and easy passes. AGY/Gemini is not available in cloud sessions.
3. **Reviewing:**
   - Every task gets a review: lens-diverse reviewers, and each finding goes to a skeptic panel (3 skeptics for important findings, 1 for minor; a majority refute kills the finding).
   - Use the Workflow tool with `review-wf.js` or `review-batch-wf.js` when it is available. Otherwise run the same panel as Agent subagents.
   - Fix rounds go back to the same implementer. Scoped re-reviews follow.
   - Park minors with a ruling only when they do not touch safety, PHI or security.
4. **Rulings:** record every decision in the ledger as `Ruling: <what> - <why> - <cost if wrong>`.
5. **Lesson:** never defer the only end-to-end run of a tool whose fix touched its main loop.

## Platform facts (binding contracts, decided in W0)

- **Lifespan (IF-01):** `async with service_runtime(app, SPEC) as runtime:` is the only statement of the lifespan. It ends with a bare `yield`. Every stop goes through `runtime.register_shutdown`. `main.py` never calls `structlog.configure`, `ProductionGuards.assert_startup` or `exception_handler`.
- **Postgres:**
  - The default pool connects as `solace_app` (NOBYPASSRLS, DML only). The migrator is `solace_migrator` (BYPASSRLS).
  - `DATABASE_URL` has no query string. TLS comes only from `POSTGRES_SSL_MODE` / `POSTGRES_SSL_ROOT_CERT`, and strict uses verify-full.
  - RLS uses `NULLIF(current_setting('app.current_user_id', true), '')::uuid`.
- **Imports and events:** imports are bare (`solace_events`, never `src.solace_events`). Event bridges pass `source_service`, and the outbox refuses a foreign or blank owner.
- **Redis:** `REDIS_URL=redis://:<urlsafe password>@redis:6379/0`. Strict refuses the dev default and passwords that are not URL-safe.
- **Strictness:** a service is strict if its own environment OR the bare `ENVIRONMENT` is staging or production. A blank service environment under a strict `ENVIRONMENT` is refused.
- **Decisions:** D-04 Bedrock for the LLM; D-07 SOPS + age for secrets; D-15 verify-full; D-16 security bumps; D-29 multi-locale with the US first. See `docs/mvp/DECISIONS.md`.

## Owner preferences

- Brief answers. Do not spend tokens on things that do not need them, and keep a good pace.
- Use they/them for the owner.
- Do not wait when a choice blocks you (owner rule, 2026-12-23): take the option that the plan or the documentation recommends, record it as a Ruling and go on. Merging to `main`, pull requests, deploying, deleting, real patient data and naming people are still the owner's.
- The first launch is a small, controlled pilot. Build crisis safety, alerts, privacy and access control as planned; where only comfort is at stake, prefer the lighter guardrail and improve it from user feedback. The clinician sign-off (X-15, X-04) comes after that launch; on-call clinicians (X-05) are needed before it.
- Explain blockers plainly, and ask before anything destructive or outward-facing.
