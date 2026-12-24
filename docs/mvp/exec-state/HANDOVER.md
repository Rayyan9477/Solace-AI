# HANDOVER: Solace-AI MVP program (read this first)

Written by the scribe agent, documentation only. Updated for 2026-12-24 at about 01:15 UTC. Each fact names its source in brackets. Anything I could not confirm is marked **not confirmed**.

## 1. Where things stand (06:02 UTC, 2026-12-24)

- **Branch:** `claude/sleepy-bell-1va8qc`. HEAD is `982fda9` (the latest commit: WS-12.10, 12.11, 15.6, 08.7, 05.10, 13.14 and 18.12 held). `main` is `1a720d3` and must not be touched without the owner. Whether the branch is pushed is **not confirmed**. [git log]
- **Commit rule:** at most one commit an hour unless urgent; the controller commits. The next commit is at 06:29 UTC. [owner rule; controller]
- **Uncommitted in the main tree** (the controller's files; they go into the next commit): the scribe's three files, the controller scripts, `wip/`, and the modified `CLAUDE.md`, `docs/mvp/*`, `services/diagnosis_service/*`, `src/solace_infrastructure/runtime/*`, `tests/bootstrap/*`. [git status]
- **Agents and worktrees are alive.** They are gone only when this session's machine is gone. Check `ps` and `docker ps` before you start a lane, and run one check at a time. Worktrees are not durable copies: the patches in `exec-state/wip/` and `exec-state/pending/` are.
- **Lane table:** `/tmp/claude-0/s/817651089420/scratchpad/w123/lanes.txt` (the controller's list, with workflow ids and worktrees). Its copy in the repo is `exec-state/tools/cloud/controller/lanes.txt`.
- **Rehearsals (controller's reports; the scribe has not checked them):**
  - W1: `stack.sh` and `w1land.sh` apply today's branch plus the merged lexicon, WS-12.6 to 12.9, 16.F2, 10.2 to 10.8, 11.2 to 11.5, 11.3 and 10.16 without a conflict.
  - W2: the joined W1 code plus the 45 held W2 patches (worktree `w2land`): 24,044 tests pass in 16 suites. One red is the known therapy case that waits for lexicon batch E1. One real clash, in a WS-10.11 test whose stand-in runtime was outdated, is fixed in `pending/WS-10.11.patch` and green twice.
- **Deadline:** W1 to W3 engineering by 2026-12-25 19:00 UTC, quality first. [owner, 10:55 UTC on 2026-12-23]

Counts per wave, from the task rows in `docs/mvp/TRACKER.md` (334 rows, by section header). W1 without the F tasks is 50 of 69 landed.

| Wave | Done | Built and reviewed, held (review) | Being built (in-progress) | Not started (todo) | Total |
|---|---|---|---|---|---|
| W0 | 65 | 0 | 0 | 0 | 65 (55 phase tasks plus 10 F tasks) |
| W1 | 51 (50 without F) | 17 | 2 | 0 | 70 (69 without F) |
| W2 | 1 | 49 | 3 | 24 | 77 |
| W3 | 0 | 26 | 4 | 34 | 64 |
| W4 | 0 | 0 | 0 | 26 | 26 |
| W5 | 0 | 0 | 0 | 32 | 32 |
| **Total** | **117** | **92** | **9** | **116** | **334** |

- Open: W1 19 task rows (17 held, 2 running: WS-12.3 and WS-05.22). The F tasks WS-12.F2, WS-12.F3 and WS-05.F2 are not in the tracker; all three are running (`ws12f2`, `ws12f3`, `ws05f2`). WS-05.F2 is the last W1 task and its live runs are done by the controller. W2 76 open, W3 64 open. W4 and W5 (58) come after, per owner.
- Pending held patches: 91 files in `exec-state/pending/`. [ls pending]
- **Finished and clean in review; the controller's check is running:** WS-05.12 (stub sign-in, W3), WS-05.22 (phrase recall suite; its live runs come at the W1 barrier), WS-04.10 (audit trail in every service, W3).

## 2. How to resume in a new session

1. Read this file, the top entries of `docs/mvp/LOG.md`, `docs/mvp/TRACKER.md`, `docs/mvp/exec-state/wip/README.md`, and the last 250 lines of `exec-state/ledger/progress.md` (long lines; cut them).
2. `git status`, `git log --oneline -5`, then `ps` and `docker ps`.
3. If `.venv/bin/python` is missing: `bash scripts/cloud/setup.sh` (3 to 5 minutes). [CLAUDE.md]
4. Tests (CLAUDE.md): `export PYTHONPATH="$PWD:$PWD/src" ENVIRONMENT=test TELEMETRY_ENABLED=false`, then `.venv/bin/python -m pytest <path> -o "addopts=" -p no:logging -q`. Run at most four pytest processes at a time. Real infrastructure needs `SOLACE_REQUIRE_REALINFRA=1` and Docker on. Remove images by tag only.
5. Sync the shared venv only when no pytest runs: `uv pip sync --python .venv/bin/python --require-hashes requirements-dev.lock`. [ledger, WS-01.F5]
6. **Rebuild a worktree from its base:** `git worktree add --detach <dir> <base>`, then `ln -s /home/user/Solace-AI/.venv <dir>/.venv`. `lane-tree.sh` does both.
7. **Apply a saved patch:** in that worktree, `git apply --3way --index <patch>`. For a wip patch the base is in `wip/README.md`. For a held patch in `pending/`, first check the base is on HEAD (`git merge-base --is-ancestor <base> HEAD`). Bases of most held patches are **not confirmed** from the sources; take them from the lane report in `exec-state/reports/`.
8. **A task with a wip patch** continues on that patch (a fix or review lane), not from the brief.
9. **Chains:** the next task of a chain starts on the reviewed tree of the one before, in its own worktree. The controller verifies and holds the earlier one meanwhile. Do not rebase onto a tree that has not been reviewed.
10. Workflow scripts in `docs/mvp/exec-state/tools/cloud/controller/`:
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

## 3. What is running now (the controller's lane table and the tracker's in-progress rows)

| Task | What it does | Worktree | Notes |
|---|---|---|---|
| WS-12.3 part D | Crisis lexicon v1 | `lexm` | W1. Part D is in review: 17 findings (11 important) are with the skeptics or in the fix round. W1 lands after parts D and E close. Tree `f2622b1` (earlier). |
| WS-12.3 items E3 and E5 | Closing batch E: start-up load time; speed tests | `lexe` | W1 critical. Join with part D and items E1 and E2 (E1, E2 follow when part D closes). |
| WS-05.22 | Deployed-configuration phrase-set recall E2E | `ws0522` | W1. Finished and clean; its live runs come at the W1 barrier. The controller's check is running. |
| WS-12.F2, WS-12.F3 | Barrier tasks (W1) | `ws12f2`, `ws12f3` | Running early on the joined W1 code (commit `03e385e`). Not in the tracker. |
| WS-05.F2 | The last W1 task; the controller does its live runs | `ws05f2` | Running (workflow `wld9x33su`). Not in the tracker. |
| WS-10.10 | Durable, encrypted Postgres checkpointer with TTL, prune and erasure | `orc8` | W2. Running on `wip/WS-10.10.patch` (base `481d315`). |
| WS-15.7 | Risk-aware fallback replies and visible LLM degradation | `ws157` | W2. Running. |
| WS-16.5 | One categories-only `safety.crisis.detected` per diagnosis turn | `ws165` | W2. Started. |
| WS-03.8 | Per-environment SOPS and age secrets rendered into root-only tmpfs | `ws038` | W3. Running. |
| WS-04.10 | Audit trail in every service (AUDIT_HMAC_KEY a required secret) | `ws0410` | W3. Finished and clean; the controller's check is running. |
| WS-05.12 | Stub OIDC provider for Google sign-in tests | `ws0512` | W3. Finished and clean; the controller's check is running. |
| WS-08.8 | Logout and revocation (W3) | `ws088` | W3. Running. Do not merge with WS-08.13 (`W3-order.md` section 6). Next: WS-08.9 to 08.14. |
| WS-17.12 | Session ownership, server-owned roles and clinician scoping in memory | `ws1712` | W3. Started. |

Held since 05:15: WS-16.4 (W2; 2,819 tests; the word lists are frozen; WS-16.20 will let the model choose risks from a closed field) and WS-17.11 (W3, memory erasure).

Held since 04:23 (already recorded): WS-12.10 and WS-12.11 (the safety chain 12.6 to 12.11 is complete), WS-15.6 and WS-08.7 (W2), WS-05.10 (W2), WS-13.14 and WS-18.12 (W3).

## 4. Held patches (built and reviewed, not on the branch)

Sources: tracker notes, `plan/W2-order.md` section 5, `plan/W3-order.md` section 6, readiness files, ledger.

**Held since 05:15:** WS-16.4 (W2) and WS-17.11 (W3). **Joint-rehearsal note:** WS-10.11's patch is updated (`pending/WS-10.11.patch`) for a clash in one of its tests, green twice.

**Held since 04:23:** WS-12.10 and WS-12.11 (W1; the safety chain 12.6 to 12.11 is complete), WS-15.6 and WS-08.7 (W2), WS-05.10 (W2), WS-13.14 and WS-18.12 (W3).

**Held since 03:26:** WS-10.13 and WS-10.14 (`pending/`, W2; merge 10.14 with or after WS-11.8), WS-14.13 (W3, the shared erasure consumer) and WS-14.16 (W3, the account chain).

**Held since 03:07:** WS-12.9 (`pending/WS-12.9.patch`, W1; the safety chain 12.6 to 12.11) and WS-10.16 (`pending/WS-10.16.patch`, W2; lands with the W1 orchestrator stack).

**Held since 02:26 (verified):** WS-08.5 (`pending/WS-08.5.patch`, W2), WS-08.6 (`pending/WS-08.6.patch`, W2; the 30-day session limit), WS-03.7 with WS-05.13 (`pending/WS-03.7.patch`, W3; one patch file).

**Held since 01:15 (verified):** WS-15.5 (`pending/WS-15.5.patch`, W2), WS-02.9 (`pending/WS-02.9.patch`, W2), WS-17.9 (`pending/WS-17.9.patch`, W2), WS-06.11 (`pending/WS-06.11.patch`, W3).

**Held earlier:**
- WS-12.7 (`pending/WS-12.7.patch`, W1): protective factors, a closed set, frozen after closing round 3 (ruling 00:58).
- WS-16.3 (`pending/WS-16.3.patch`, W2): diagnosis screens first; the session store is read outside the session lock and repeated if a session ended meanwhile (ruling 00:47).
- WS-09.14 (`pending/WS-09.14.patch`, W3): record ids stay readable in logs.
- WS-10.11 (held 23:26, until the W1 barrier), WS-08.4 (held 23:34, until the W1 barrier), WS-12.8 (held 23:55, part of the safety chain).

**Landed on the branch (W1):** WS-13.13 (`512f11a`).

**W1 chat stack (11 tasks, all held): they wait for the lexicon, WS-12.6 and WS-16.F2.** Landing order:
1. The lexicon (WS-12.3: wip part D, then the closing batch).
2. WS-12.6 (`pending/WS-12.6.patch`, tree `6fd4401`).
3. WS-16.F2 (`pending/WS-16.F2.patch`, no tracker row). Must land before WS-11.2 and WS-16.3. Diagnosis uses the shared crisis screen; flags only at HIGH or CRITICAL.
4. The stack, landed together in this order: WS-10.2 (`4a30a65`), 10.3 (`31d2053`, on 10.2), 10.4 (`d36c425`, on 10.2 and 10.3), 10.5 (after WS-06.F1), 10.6, 11.4, 11.5, 10.7, 11.2 (after 16.F2 and WS-13.7's legacy shim), 10.8, and 11.3 last. WS-11.3 needs WS-04.F3, which is on the branch since `db25803`. WS-10.2's base being on HEAD is **not confirmed**.
5. WS-12.7 and WS-12.8 with the safety chain: 12.6, 12.7, 12.8, 12.9 with nothing between 12.8 and 12.9.

**Migration slots** (`W2-order.md` section 5):
- Slot 011: WS-09.10 `audit_events` (held).
- Slot 012: WS-14.11 and WS-14.14 as one patch (`pending/WS-14.11.patch`).
- Slot 016: WS-11.6 `orchestrator_threads` under RLS. Slot 017: WS-10.9 (same patch as 11.6).
- Slot 018: WS-17.3 (memory RLS). Slot 019: WS-15.3 (`outcome_measures`). Slot 020: WS-16.2 (diagnosis ciphertext columns). Slot 021: WS-18.3 (profiles and tombstone).
- **After each landing, recreate every database at head** (`docker compose down -v`). The schema check cannot see an amended slot. WS-06.10 also needs dev databases past slot 010 recreated (`ix_event_outbox_claimable`).

**Pairs that land together:** WS-03.7 with WS-05.13; WS-09.12 with WS-09.16; WS-07.8 with WS-07.12; WS-11.6 with WS-10.9; WS-14.11 with WS-14.14; WS-18.13 with WS-18.14; WS-17.10 with WS-17.13; WS-15.15 with WS-15.23; WS-05.15 with WS-05.16; WS-08.10 with WS-08.11; WS-08.13 with WS-08.21; WS-11.16, 11.17 and 11.19 are one handler review. **Do not merge:** WS-09.11 with anything; WS-15.13 with WS-15.16; WS-14.16 with WS-14.17; WS-08.8 with WS-08.13.

**Held in W2 (review, 37) and W3 (review, 17):** the full lists are in `docs/mvp/TRACKER.md` (rows with status `review`, by section). WS-04.8 goes first in its lane: 10.10, 14.10, 16.8, 16.9, 17.5 and 18.4 wait for it. Real order: 09.7, then 09.8, then 04.8. Real-infrastructure and bug-round notes are in `exec-state/ledger/handoffs.md`.

**Gates:** the W1 barrier (E1 to E8 in `plan/W1-next-steps-plan.md` section 6; that plan is dated 2026-12-07, so check it before use). The controller runs the tiers here: rebuilt images, unit, real infrastructure, and E2E in dev and strict. It does not wait for CI. The clinical gate R-33 is open (owner, 10:45 UTC on 2026-12-23).

## 5. Next steps in order

**Until W1 closes (17 held, 2 running, and the F tasks WS-12.F2, WS-12.F3 and WS-05.F2):**
1. The 06:29 commit (controller): the held WS-16.4 and WS-17.11, the finished WS-05.12, WS-05.22 and WS-04.10 after their check, the updated `pending/WS-10.11.patch`, `wip/` via `save-state.sh`, and the docs.
2. WS-12.3: fix the 17 review findings of part D, finish closing batch E (E3 and E5 running; E1 and E2 after part D), then close and land.
3. The safety chain 12.6 to 12.11 lands together (held). WS-12.9's two file deletions land with it.
4. Land WS-12.6 and WS-16.F2, then the chat stack in the order of section 4, WS-11.3 last, with WS-10.16. Repeat the landing rehearsal (`stack.sh`, `w1land.sh`) on the real landing.
5. WS-05.22 after the lexicon closes; WS-12.F2 and WS-12.F3 (running); WS-05.F2 last, after its live runs at the W1 barrier.
6. W1 barrier (E1 to E8), run here.
7. To-do at the W1 close: update the wording of DECISIONS.md D-05, D-06, D-21, D-22, D-28 and D-29. They still say sign-off before go-live; the 10:45 UTC ruling moved it to after the launch.

**Then W2 (76 open):** running: WS-10.10, WS-15.7, WS-16.5. Held: WS-15.5, WS-02.9, WS-17.9, WS-08.5, WS-08.6, WS-10.13, WS-10.14, WS-10.16, WS-15.6, WS-08.7, WS-05.10, WS-16.4. The W2 landing rehearsal (`w2land`) passed on the joined W1 code (24,044 tests in 16 suites; one known red waits for lexicon batch E1). Critical path (`W2-order.md`): 09.7, 09.8, 04.8, 10.10, 11.7, 11.8, 11.9, 11.10, 11.13, 11.15. WS-06.F3 (move `CrisisPublishRetrier` into `solace_events`) before therapy and diagnosis go live; its brief is **not confirmed**. One full stack at a time.

**Then W3 (64 open):** running: WS-03.8, WS-04.10 (finished), WS-05.12 (finished), WS-08.8, WS-17.12. Held: WS-03.7 with WS-05.13, WS-06.11, WS-14.13, WS-14.16, WS-13.14, WS-18.12, WS-17.11, WS-09.9 to 09.11. For the W3 landing: `AUDIT_HMAC_KEY` is needed in the set-up of tests that start an audited service, and databases made before WS-09.10 must be recreated (`handoffs.md`).

**Then** W4 (26) and W5 (32) and AWS, after W3 engineering, per owner.

## 6. Waiting for the owner (none of these blocks the build)

- **X-05** (open): at least two named on-call clinicians and a fallback mailbox. Blocks go-live.
- **X-07** (open): public age recipients for SOPS, by the end of W3.
- **X-14** (open): allow `pkg-containers.githubusercontent.com` for cloud egress.
- **X-01, X-03, X-08, X-09** (open): AWS deployer policy, SES identity, Bedrock model ids, extra locales. The owner configures AWS later. X-02 (BAA) is done.
- **X-06** (open): legal review.
- **X-15 and X-04:** clinician sign-off after a controlled launch (owner, 10:45 UTC on 2026-12-23). Not a blocker.
- **Owner only:** merging to `main`, pull requests, deploys, deletes, real patient data, spending or accounts, naming people, legal sign-off. The owner will merge the PR at the end.
- **Mobile app:** the Google redirect must be an https app link, and the app must send a locale with a region (`en-US`). [W3-order section 7]

## 7. Known red tests and known traps

**Known red:**
- `services/safety_service/tests/test_events.py::TestSafetyEventPublishing::test_no_events_emitted_without_publisher`: red in cloud sessions, green on the owner's machine (B-1, WS-12.6).
- `tests/migrations` TLS cases (4): red only when Docker is off.
- The danger-to-others parity test in WS-15.4: red by ruling (21:53 on 2026-12-23), until WS-12.3 or X-15 decides.
- The 12 kafka `test_topics` baseline cases: the WS-06.14 row says done with them green. **Confirm before relying on that.**

**Traps:**
- Briefs and readiness files give Windows commands and `checkpoint.ps1`. Use the CLAUDE.md commands. Briefs say "no git commit"; the controller commits.
- `ready.py` counts held (review) tasks as done for dependencies, so a task that depends on a held patch must have that patch applied first.
- Phase-B dependencies in `W1-schedule.json` and `pick_ready.py` leave out phase-A edges. `schedule_dag.json` misses edges: 04.8 after 09.7 and 09.8; 11.9 after 15.5; 11.10 after 16.5 to 16.7; 11.15 after 11.13 and 04.9; 05.11 after WS-05.F2; WS-09.11 is missing.
- After a migration slot lands, recreate the databases (section 4).
- The entrypoint exits 1 when `NAME` and `NAME_FILE` are both set. Overlays must not set a plain secret name.
- `docker compose exec` does not see variables the entrypoint exports. Healthchecks and exec need the entrypoint path (WS-03.16, WS-04.12, nightly verify).
- `publish(conn=)` needs an open transaction. Do not log `EventPublishError` with a traceback: its cause can quote payload text (PHI).
- The lexicon loader skips its lint when the digest matches a checked-in digest (21:57 on 2026-12-23). The tests still run the full lint and check the digest.
- Keep LangSmith tracing off in every environment while PYSEC-2026-4406 is open (it makes the orjson path live).
- Redis down (D13, 12:56 on 2026-12-23): access and service tokens pass; refresh and API-key tokens are refused.
- Sessions end at the latest 30 days after sign-in, however often they are refreshed (ruling 00:33 on 2026-12-24).
- The crisis strictness rule is "service environment OR bare `ENVIRONMENT`" (CLAUDE.md). A blank service environment under a strict `ENVIRONMENT` is refused.
- The chat LLM timeout cannot be set above 10 s (WS-10.11 ruling, 23:26 on 2026-12-23). A bad chat-agent setting stops the start.
- Open cross-process issue: one turn per thread across processes has no owner. Until someone owns it, pin one worker in a deploy test.
- The memory service keeps a user's last 20 messages in clear for up to 4 hours (tier 2). Fix before real data.

## 8. Working rules in force (owner)

- Work only in this session on `claude/sleepy-bell-1va8qc`. Do not create other sessions. Push only to that branch.
- Use many agents. Start a lane only while the 5-minute load is under about 15 and memory is above 4 GB. At most four container lanes and one full stack. At most four pytest processes (CLAUDE.md).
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
- The tracker shows WS-15.5, WS-08.5, WS-02.9, WS-03.7, WS-05.13 and WS-06.11 as in-progress although they are finished and awaiting the controller's final check.
