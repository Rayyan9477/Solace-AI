# HANDOVER: Solace-AI MVP program (read this first)

Written by the scribe agent, documentation only. Updated for the commit due at 23:00 UTC on 2026-12-23 (the controller makes that commit). Each fact names its source in brackets. Anything I could not confirm is marked **not confirmed**.

## 1. Where things stand (23:00 UTC, 2026-12-23)

- **Branch:** `claude/sleepy-bell-1va8qc`. HEAD is `66c9b49` (21:57 UTC) until the 23:00 commit lands. `main` is `1a720d3` and must not be touched without the owner. [git]
- **Commit rule:** at most one commit an hour unless urgent. The 23:00 commit is due now; the next routine one is after 00:00 UTC. [owner rule]
- **Going into the 23:00 commit** (controller's files, not the scribe's): WS-04.F3 (`/ready` answers in time while Postgres is silent; needed before WS-11.3 lands), the controller scripts, the docs, `wip/`, `briefs/WS-12.3-E-brief.md`, and the held patches and reports of WS-02.8, WS-11.3 and WS-17.7. Also modified in the main tree: `CLAUDE.md`, `docs/mvp/*`, `services/diagnosis_service/*`, `src/solace_infrastructure/runtime/*`, `tests/bootstrap/*`. [git status 22:57]
- **Agents and worktrees are alive now.** They are gone only when this session's machine is gone. Check `ps` and `docker ps` before you start a lane; the load was above 15 at 22:08. Worktrees are not durable copies: the patches in `exec-state/wip/` and `exec-state/pending/` are.

Counts per wave, from the task rows in `docs/mvp/TRACKER.md` (334 rows, by section header). W1 without the F tasks is 49 of 69; the main number is 49 of 69.

| Wave | Done | Built and reviewed, held (review) | Being built (in-progress) | Not started (todo) | Total |
|---|---|---|---|---|---|
| W0 | 65 | 0 | 0 | 0 | 65 (55 phase tasks plus 10 F tasks) |
| W1 | 50 (49 without F) | 12 | 3 | 5 | 70 (69 without F) |
| W2 | 1 | 34 | 6 | 36 | 77 |
| W3 | 0 | 16 | 4 | 44 | 64 |
| W4 | 0 | 0 | 0 | 26 | 26 |
| W5 | 0 | 0 | 0 | 32 | 32 |
| **Total** | **116** | **62** | **13** | **143** | **334** |

- Open until W3 closes: W1 20, W2 76, W3 64 (160 tasks). W4 and W5 (58) come after, per owner.
- Pending held patches: 62 files in `exec-state/pending/` (includes the WS-12.3 parts and the F-task patches WS-16.F2 and WS-17.F1). [ls pending]

## 2. How to resume in a new session

1. Read this file, the top entry of `docs/mvp/LOG.md`, `docs/mvp/TRACKER.md`, `docs/mvp/exec-state/wip/README.md`, and the last 250 lines of `exec-state/ledger/progress.md` (long lines; cut them).
2. `git status`, `git log --oneline -5`, then `ps` and `docker ps`.
3. If `.venv/bin/python` is missing: `bash scripts/cloud/setup.sh` (3 to 5 minutes). [CLAUDE.md]
4. Tests (CLAUDE.md): `export PYTHONPATH="$PWD:$PWD/src" ENVIRONMENT=test TELEMETRY_ENABLED=false`, then `.venv/bin/python -m pytest <path> -o "addopts=" -p no:logging -q`. Real infrastructure needs `SOLACE_REQUIRE_REALINFRA=1` and Docker on. Remove images by tag only.
5. Sync the shared venv only when no pytest runs: `uv pip sync --python .venv/bin/python --require-hashes requirements-dev.lock`. [ledger, WS-01.F5]
6. **Rebuild a worktree from its base:** `git worktree add --detach <dir> <base>`, then `ln -s /home/user/Solace-AI/.venv <dir>/.venv`. `lane-tree.sh` does both.
7. **Apply a saved patch:** in that worktree, `git apply --3way --index <patch>`. For a wip patch the base is in `wip/README.md`. For a held patch in `pending/`, first check the base is on HEAD (`git merge-base --is-ancestor <base> HEAD`). The base of most held patches is **not confirmed** from the sources; take it from the lane report in `exec-state/reports/`.
8. **A task with a wip patch** continues on that patch (a fix or review lane), not from the brief.
9. Workflow scripts in `docs/mvp/exec-state/tools/cloud/controller/`:
    - `ready.py`: counts per wave and the ready tasks. It leaves out F tasks and the `fixing` status.
    - `lane.py`: prints one finished lane's outcome, files, surviving findings and rulings.
    - `record.py`: writes a lane's ledger entries, rulings, hand-offs and tracker row.
    - `hold.sh` (sourced function): records a task as held, commits it on the lane's local stack and saves `pending/<task>.patch`.
    - `check-hold.sh`: checks a lane's files against its head tree and runs each test group, then holds the task.
    - `land.sh`: verifies and stages one lane's files on the branch; the caller commits. It refuses foreign edits in the main tree.
    - `lane-tree.sh`: a detached worktree of HEAD for one lane, sharing the venv.
    - `save-state.sh`: copies the controller scripts, `wip/` and `lanes.txt` into the repo for the next commit.
    - `clinical.sh`: runs `tests/clinical` in shards, then the timing cases.
    - `shardplug.py`: pytest plugin; `SHARD=i/n` keeps every n-th test.
    - `peek.py`: the last events of a running agent transcript.
    - `audit-held.py`: compares held patches with lane commits, the tracker and the ledger.
    - `fix-lane.js`: a closing-fix workflow for the last findings of a held task, then re-review. No git writes.
    - `task-lane3.js` (W1), `task-lane-w2b.js` (W2), `task-lane-w3.js` (W3): one task through implement, two-lens review, skeptic panel, fix rounds and re-review. No git writes.
    - `lanes.txt`: unfinished lanes, with workflow id, worktree and hold condition (updated by save-state).

## 3. What is being built now (`wip/README.md`, tracker, briefs)

| Task | What it does | Patch and base | Notes |
|---|---|---|---|
| WS-12.3 | Crisis lexicon v1: `screen_text`, the 200+ phrase set and the clinical record | `wip/WS-12.3-D.patch` (merge `47cd71d` plus part D), base `7a9fb1c` | Part D first. Then the closing batch in `briefs/WS-12.3-E-brief.md`: first-person danger forms named in the WS-15.4 report, one false CRITICAL (rule SI-END-IT-INTENT), and start-up load time (skip lint by digest; ruled, not built). Then it closes and lands. |
| WS-12.7 | Protective factors are evidence only and never lower the published score | `wip/WS-12.7.patch`, base `8590c6e` | Three review rounds done; in a closing round under a closed rule (ledger). |
| WS-12.8 | Synchronous outbox publisher and category-only safety event payloads | `wip/WS-12.8.patch`, base `8590c6e` | Started beside WS-12.7 in worktree `ws128`. |
| WS-08.4 | Session-bound tokens: refresh needs a live session; logout and password change revoke sessions | `wip/WS-08.4.patch`, base `481d315` | W2. Stack listed in `wip/README.md`. |
| WS-15.5 | Therapy publishes one categories-only `safety.crisis.detected` per crisis turn | `wip/WS-15.5.patch`, base `02a4fcd` | W2. |
| WS-16.3 | Diagnosis screens every message with the shared lexicon before any LLM call | `wip/WS-16.3.patch`, base `93a0896` | W2. Needs WS-16.F2 merged. |
| WS-17.9 | Context assembly reads durable history, previous summary, known facts and safety state | `wip/WS-17.9.patch`, base `3c63f2a` | W2. Started on held WS-17.7. |
| WS-02.9 | Leak detector that runs; query timeouts reported as timeouts | `wip/WS-02.9.patch`, base `66c9b49` | W2. Started on held WS-02.8. |
| WS-10.11 | Chat agent sends thread history to the LLM and reports an LLM outage | `wip/WS-10.11.patch`, base `29db609` | W2. |
| WS-09.14 | UUIDs survive the sanitizer | `wip/WS-09.14.patch`, base `481d315` | W3. |
| WS-06.11 | Event-table erasure, retention purge, `user.erasure.completed` schema | `wip/WS-06.11.patch`, base `f9e21db` | W3. |
| WS-03.7 with WS-05.13 | File-delivered secrets in both profiles; harness secrets from files (IF-22) and the secrets E2E written red | `wip/WS-03.7.patch`, base `f5f6ae4` | W3. The two cannot land apart. Needs WS-04.8. |

Next to start: **WS-10.10** (durable encrypted Postgres checkpointer) on the full chat stack, worktree `orc8`.

## 4. Held patches (built and reviewed, not on the branch)

Sources: tracker notes, `plan/W2-order.md` section 5, `plan/W3-order.md` section 6, readiness files, ledger.

**W1 chat stack: all 11 tasks are held and wait only for the lexicon, WS-12.6 and WS-16.F2.** Landing order:
1. The lexicon (WS-12.3: wip part D, then the closing batch).
2. WS-12.6 (`pending/WS-12.6.patch`, tree `6fd4401`).
3. WS-16.F2 (`pending/WS-16.F2.patch`, no tracker row). Must land before WS-11.2 and WS-16.3. Diagnosis uses the shared crisis screen; flags only at HIGH or CRITICAL.
4. The stack, landed together in this order: WS-10.2 (`4a30a65`), 10.3 (`31d2053`, on 10.2), 10.4 (`d36c425`, on 10.2 and 10.3), 10.5 (after WS-06.F1), 10.6, 11.4, 11.5, 10.7, 11.2 (after 16.F2 and WS-13.7's legacy shim), 10.8, and 11.3 last. **WS-11.3 (`pending/WS-11.3.patch`, held at 22:57) needs WS-04.F3 on the branch first.** WS-10.2's base being on HEAD is **not confirmed**.
5. WS-12.7 (wip) after WS-12.6; WS-12.8 (wip) with it.

**Migration slots** (`W2-order.md` section 5):
- Slot 011: WS-09.10 `audit_events` (held).
- Slot 012: WS-14.11 and WS-14.14 as one patch (`pending/WS-14.11.patch`).
- Slot 016: WS-11.6 `orchestrator_threads` under RLS. Slot 017: WS-10.9 (same patch as 11.6).
- Slot 018: WS-17.3 (memory RLS). Slot 019: WS-15.3 (`outcome_measures`). Slot 020: WS-16.2 (diagnosis ciphertext columns). Slot 021: WS-18.3 (profiles and tombstone).
- **After each landing, recreate every database at head** (`docker compose down -v`). The schema check cannot see an amended slot. WS-06.10 also needs dev databases past slot 010 recreated (`ix_event_outbox_claimable`).

**Pairs that land together:** WS-03.7 with WS-05.13; WS-09.12 with WS-09.16; WS-07.8 with WS-07.12; WS-11.6 with WS-10.9; WS-14.11 with WS-14.14; WS-18.13 with WS-18.14; WS-17.10 with WS-17.13; WS-15.15 with WS-15.23; WS-05.15 with WS-05.16; WS-08.10 with WS-08.11; WS-08.13 with WS-08.21; WS-11.16, 11.17 and 11.19 are one handler review. **Do not merge:** WS-09.11 with anything; WS-15.13 with WS-15.16; WS-14.16 with WS-14.17; WS-08.8 with WS-08.13.

**Held in W2 (review, 34):** 04.8, 04.9, 08.1, 08.2, 08.3, 09.6, 09.7, 09.8, 10.12, 10.9, 11.6, 14.10, 14.11, 14.12, 15.12, 15.3, 15.4, 15.8, 16.2, 17.3, 17.4, 17.5, 17.6, 17.7, 17.8, 18.10, 18.11, 18.3, 18.4, 18.5, 18.6, 18.7, 18.9, 02.8. WS-04.8 goes first in its lane (10.10, 14.10, 16.8, 16.9, 17.5 and 18.4 wait for it). Real order: 09.7, then 09.8, then 04.8.

**Held in W3 (review, 16):** 03.20 (with W1 and W2), 07.8, 07.12, 09.9, 09.10, 09.11, 09.12, 09.13, 09.16, 09.17, 13.15, 14.14, 14.15, 17.10, 18.13, 18.14.

**Gates:** the W1 barrier (E1 to E8 in `plan/W1-next-steps-plan.md` section 6; that plan is dated 2026-12-07, so check it before use). The controller runs the tiers here: rebuilt images, unit, real infrastructure, and E2E in dev and strict. It does not wait for CI. The clinical gate R-33 is open (owner, 10:45 UTC).

## 5. Next steps in order

**Until W1 closes (20 tasks):**
1. Make the 23:00 commit (controller): WS-04.F3, the controller folder, `wip/` via `save-state.sh`, the held WS-02.8, WS-11.3 and WS-17.7 patches, the briefs and the docs.
2. WS-12.3 part D, then the closing batch (`briefs/WS-12.3-E-brief.md`), review, close and land.
3. WS-12.7 closing round, then land WS-12.6 and WS-16.F2 before the chat stack.
4. WS-10.10 on the full chat stack (worktree `orc8`).
5. Land the chat stack in the order of section 4 (WS-11.3 last, after WS-04.F3).
6. WS-12.8 (in `ws128`), then WS-12.9, WS-12.10 and WS-12.11, and WS-05.22 after the lexicon closes; WS-13.13 is ready.
7. W1 barrier (E1 to E8), run here.
8. To-do at the W1 close: update the wording of DECISIONS.md D-05, D-06, D-21, D-22, D-28 and D-29. They still say sign-off before go-live; the 10:45 UTC ruling moved it to after the launch.

**Then W2 (76 tasks):** the gate is open, so the gated tasks may start once their code dependencies have landed. Critical path (`W2-order.md`): 09.7, 09.8, 04.8, 10.10, 11.7, 11.8, 11.9, 11.10, 11.13, 11.15. In progress: WS-02.9 on 02.8 (held), WS-17.9 on 17.7 (held). Ready from `ready.py`: 10.14, 10.16, and 05.11 after WS-05.F2 (brief written, not built). WS-06.F3 (move `CrisisPublishRetrier` into `solace_events`) before therapy and diagnosis go live; its brief is **not confirmed**. Seven lanes are in `W2-order.md` section 1. One full stack at a time.

**Then W3 (64 tasks):** `W3-order.md`: 03.7 with 05.13 (after 04.8), then 03.8 (ready), then 04.11. 04.10 after 03.7; it needs 09.9, 09.10 and 09.11. 05.12, 13.14 and 14.19 are ready. The full stack is the bottleneck for 04.10, 04.11, 05.15 and 05.16.

**Then** W4 (26) and W5 (32) and AWS, after W3 engineering, per owner.

## 6. Waiting for the owner (none of these blocks the build)

- **X-05** (open): at least two named on-call clinicians and a fallback mailbox. Blocks go-live.
- **X-07** (open): public age recipients for SOPS, by the end of W3.
- **X-14** (open): allow `pkg-containers.githubusercontent.com` for cloud egress.
- **X-01, X-03, X-08, X-09** (open): AWS deployer policy, SES identity, Bedrock model ids, extra locales. The owner configures AWS later. X-02 (BAA) is done.
- **X-06** (open): legal review.
- **X-15 and X-04:** clinician sign-off after a controlled launch (owner, 10:45 UTC). Not a blocker.
- **Owner only:** merging to `main`, pull requests, deploys, deletes, real patient data, spending or accounts, naming people, legal sign-off. The owner will merge the PR at the end.
- **Mobile app:** the Google redirect must be an https app link, and the app must send a locale with a region (`en-US`). [W3-order section 7]

## 7. Known red tests and known traps

**Known red:**
- `services/safety_service/tests/test_events.py::TestSafetyEventPublishing::test_no_events_emitted_without_publisher`: red in cloud sessions, green on the owner's machine (B-1, WS-12.6).
- `tests/migrations` TLS cases (4): red only when Docker is off.
- The danger-to-others parity test in WS-15.4: red by ruling (21:53), until WS-12.3 or X-15 decides.
- The 12 kafka `test_topics` baseline cases: the WS-06.14 row says done with them green. **Confirm before relying on that.**

**Traps:**
- Briefs and readiness files give Windows commands and `checkpoint.ps1`. Use the CLAUDE.md commands. Briefs say "no git commit"; the controller commits.
- `ready.py` counts held (review) tasks as done for dependencies, so a task that depends on a held patch must have that patch applied first.
- Phase-B dependencies in `W1-schedule.json` and `pick_ready.py` leave out phase-A edges. `schedule_dag.json` misses edges: 04.8 after 09.7 and 09.8; 11.9 after 15.5; 11.10 after 16.5 to 16.7; 11.15 after 11.13 and 04.9; 05.11 after WS-05.F2; WS-09.11 is missing.
- After a migration slot lands, recreate the databases (section 4).
- The entrypoint exits 1 when `NAME` and `NAME_FILE` are both set. Overlays must not set a plain secret name.
- `docker compose exec` does not see variables the entrypoint exports. Healthchecks and exec need the entrypoint path (WS-03.16, WS-04.12, nightly verify).
- `publish(conn=)` needs an open transaction. Do not log `EventPublishError` with a traceback: its cause can quote payload text (PHI).
- The lexicon loader skips its lint when the digest matches a checked-in digest (21:57 ruling). The tests still run the full lint and check the digest.
- Keep LangSmith tracing off in every environment while PYSEC-2026-4406 is open (it makes the orjson path live).
- Redis down (D13, 12:56 ruling): access and service tokens pass; refresh and API-key tokens are refused.
- The crisis strictness rule is "service environment OR bare `ENVIRONMENT`" (CLAUDE.md). A blank service environment under a strict `ENVIRONMENT` is refused.
- Open cross-process issue: one turn per thread across processes has no owner. Until someone owns it, pin one worker in a deploy test.
- The memory service keeps a user's last 20 messages in clear for up to 4 hours (tier 2). Fix before real data.

## 8. Working rules in force (owner)

- Work only in this session on `claude/sleepy-bell-1va8qc`. Do not create other sessions. Push only to that branch.
- Use many agents. Start a lane only while the 5-minute load is under about 15 and memory is above 4 GB. At most four container lanes and one full stack. CLAUDE.md now allows four pytest processes.
- No compromise on quality: no review round, test, real-infrastructure proof or wave barrier is dropped to meet the date.
- At most one git commit an hour unless urgent. No pull request or merge without the owner. Delete nothing. Never force-push.
- Very short, plain updates in chat.
- When blocked, take the recommended decision from the plan or documentation, record it as a Ruling in `ledger/progress.md`, and go on.
- Target: W1 to W3 engineering by 2026-12-25 19:00 UTC, if quality allows. W4, W5 and AWS afterwards.
- Docs-only tasks go to Haiku. New lanes use the installed specialist reviewers.
- Never open a `.env` file. No secrets in any output. No real patient data in cloud sessions.

## 9. Open contradictions between the sources

- `ready.py` drops the 10 F tasks and the `fixing` status, so it under-counts done by 10 and omits WS-12.3. It also reports WS-04.10 as done where its task row says todo.
- `W3-order.md` section 7 says the ruling for pages to clinicians without consent (WS-11.20) was never ledgered. **Not confirmed.**
- The readiness files and `plan/W1-next-steps-plan.md` cite older commits and old paths; check them before use.
- WS-16.F2, WS-17.F1, WS-05.F2, WS-12.F2, WS-12.F3 and WS-06.F3 have no tracker rows; they appear in the ledger and briefs.
