# Solace-AI: instructions for Claude Code (local and cloud sessions)

Solace-AI is a mental-health AI companion backend. It has 10 FastAPI microservices: orchestrator, user, safety, notification, diagnosis, memory, therapy, personality, config (frozen by D-19) and analytics. The stack is Python 3.12, LangGraph, Kafka with a transactional outbox, PostgreSQL with FORCE row level security, Redis, optional Weaviate and ClickHouse. It uses structlog, Pydantic and async throughout.

Shared packages live in `src/`: `solace_clinical` (crisis lexicon and screen; no service uses it yet), `solace_common`, `solace_events`, `solace_security`, `solace_infrastructure` (including the IF-01 runtime) and `solace_testing`. The services live in `services/`.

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
  - Commit at every task checkpoint, with messages such as `WS-12.1: fix round 2 (...)`, and push so nothing is lost if the cloud VM is reclaimed.
  - Never force-push, never delete branches, and never push to `main` without the owner.
- **First step in a cloud session:** if `.venv/bin/python` is missing, run `bash scripts/cloud/setup.sh` (about 3-5 minutes). It builds the Python 3.12 venv from the hash-pinned locks.

## How to run tests

Run one pytest process at a time; parallel large runs stall.

```bash
export PYTHONPATH="$PWD:$PWD/src" ENVIRONMENT=test TELEMETRY_ENABLED=false
.venv/bin/python -m pytest <path> -o "addopts=" -p no:logging -q
```

- Real-infrastructure tests (Postgres, Kafka or Redis in Docker) run with `SOLACE_REQUIRE_REALINFRA=1`.
- Remove images by tag (`docker rmi <tag>`, never `-f <id>`), and leave no containers or volumes behind.
- `.venv/bin/python scripts/ci/run_suites.py --tier unit` runs every unit suite, one process each (about 5 minutes).
- Known baseline red (W1 entry baseline of 2026-12-01, `docs/mvp/exec-state/reports/W1-entry-baseline.md`, plus the cloud and CI cases ruled on 2026-12-22). Any other red is a regression: fix it, or log a Ruling before you list it here.
  - `tests/solace_infrastructure/kafka/test_topics.py`: 12 cases (owner WS-06.14).
  - `tests/security/test_config_secrets_hardening.py::test_p2_15_env_debug_disabled`: red where there is no `.env` file, so in CI and cloud sessions (owner WS-03.F2). Do not create a `.env` to turn it green.
  - `services/safety_service/tests/test_events.py::TestSafetyEventPublishing::test_no_events_emitted_without_publisher`: red in CI and cloud sessions, green on the owner's machine (B-1, owner WS-12.6).
  - `tests/build/test_mvp_359_lock_has_no_unaccepted_advisories.py`: 2 cases in the CI real-infra job (new advisories in the locks; the supply-chain gate is WS-01.10).
  - 4 cases in `tests/migrations` (TLS against a real Postgres): red only when Docker is off, so start Docker before you read them as a failure.
- Not accepted, still to be settled: `tests/clinical/test_screen_text_properties.py::test_budget_holds_with_a_line_break_about_every_forty_characters` took 6.3 to 7.7 ms against its 5 ms budget in a cloud session on 2026-12-22, but passes in CI. Check it in the WS-12.3 fix round; do not raise the budget to get green.
- `main` is red in CI and has no branch protection, so compare failures with this list by test name. The E2E job runs only on manual dispatch.

## The MVP remediation program (current work)

- **Plan:** `docs/superpowers/plans/2026-10-18-mvp-remediation.md`, with 18 workstream plans in `docs/superpowers/plans/2026-10-18-mvp-remediation/`. There are 334 tasks in waves W0 to W5 (`TRACKER.md` has the live count).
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
- **State (2026-12-22, `main` at `1a720d3`):** 78 of 334 tasks are done. W0 is 55/55 (barrier tree `fe7022d`). W1 phase A is 12/34, run without Docker and merged in PR #8; W1 phase B has not started.
  - WS-12.3 (lexicon v1) is `blocked` in the tracker and in fix round 3: slices 1 and 2 are committed (`6c1ea6b`), slice 1 has 4 open re-review findings, and slices 3 and 4 are pending.
  - Step 0 of the next-steps plan (the workflow rework and state tools) is committed (`3b004d6`).
  - Open: the crisis E2E is XFAIL at `provision_clinician` until WS-14.9.
  - Next: follow `plan/W1-next-steps-plan.md`: finish WS-12.3, then the rest of phase A (nearly all of it needs Docker), then phase B. R-2 (no phase-B task before phase A closes) is relaxed in cloud runs: a phase-B task may run in its own git worktree once its real dependencies are done. Those are listed in `briefs/W1-readiness.md`, not in `pick_ready.py`; that file also corrects each brief against the code, so read a task's section before you dispatch it. Read rulings R-1 to R-13 in `plan/W1-preflight-scan.md` and R-14 onward in the next-steps plan first.
  - Owner gates: X-15 (clinician for lexicon v1) before W1 clinical sign-off; X-04, X-05, X-14.
  - Work is committed on branches and merged through PRs (D-17 superseded); never merge or push to `main` without the owner.
- **Tools** (cross-platform, in `docs/mvp/exec-state/tools/`):
  - `mvp_exec.py` with the subcommands `checkpoint`, `review-package`, `extract-brief`, `ledger` and `handoff`;
  - `pick_ready.py`: the dependency-ready tasks and their mutex conflicts;
  - `review-wf.js` and `review-batch-wf.js`: review workflows;
  - `w1-phase-wf.js`: the W1 phase workflow (makes no git writes), with `build_w1_schedule.py` for its schedule and `append_commit_cmds.py` for the owner's commit script;
  - `restore_from_tree.py`: restores files from a checkpoint tree (controller only).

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
- Explain blockers plainly, and ask before anything destructive or outward-facing.
