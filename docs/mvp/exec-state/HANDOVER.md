# HANDOVER: Solace-AI MVP program (read this first)

Written by the scribe agent, documentation only. Updated for 2026-12-24 at about 01:15 UTC. Each fact names its source in brackets. Anything I could not confirm is marked **not confirmed**.

## 1. Where things stand (10:10 UTC, 2026-12-24)

- **Branch:** `claude/sleepy-bell-1va8qc`. HEAD is `9fd5a2c` (09:14 UTC; program state: WS-10.10 held; WS-15.7, WS-16.5, WS-17.12 and WS-12.F3 reviewed). It is pushed. `main` is `1a720d3` and must not be touched without the owner. [git log; controller]
- **Commit rule:** at most one commit an hour unless urgent; the controller commits. The next commit is at about 10:16 UTC. [owner rule; controller]
- **Uncommitted in the main tree** (the controller's files; they go into the next commit): the scribe's three files, the controller scripts, `wip/`, and the modified `CLAUDE.md`, `docs/mvp/*`, `services/diagnosis_service/*`, `src/solace_infrastructure/runtime/*`, `tests/bootstrap/*`. [git status]
- **Agents and worktrees are alive.** They are gone only when this session's machine is gone. Check `ps` and `docker ps` before you start a lane, and run one check at a time. Worktrees are not durable copies: the patches in `exec-state/wip/` and `exec-state/pending/` are.
- **Lane table:** `/tmp/claude-0/s/817651089420/scratchpad/w123/lanes.txt` (copied into section 3).
- **First live run of the joined W1 code (controller; worktree `w1live`, image tag `w1live`, dev profile):** the stack came up healthy. All 8 cases of `tests/e2e/test_crisis_alert_e2e.py` first failed at hop `verify_email`, because notification-service refused the test addresses. That is fixed as the new W1 task **WS-13.F3** (patch in `pending/`, two-lens review running). Then 8 passed: message, resources, one page, acknowledgement by link. Steps 2 and 3 are as expected; step 4 (all of `tests/e2e`, dev) is running; step 5 (phrase recall) and the strict profile follow. All of it must be repeated on the final word list. [controller]
- **New rule:** the controller's hold check runs only the changed test files plus the shared gates (`light-hold.sh`). The full suites run in the lane and again on the joined code before landing. [controller]
- **WS-03.8 (W3)** was held after the final check (the earlier 2-hour limit is resolved in this check).
- **Deadline:** W1 to W3 engineering by 2026-12-25 19:00 UTC, quality first. [owner, 10:55 UTC on 2026-12-23]

Counts per wave, from the task rows in `docs/mvp/TRACKER.md` (334 rows, by section header). W1 without the F tasks is 50 of 69 landed.

| Wave | Done | Built and reviewed, held (review) | Being built (in-progress) | Not started (todo) | Total |
|---|---|---|---|---|---|
| W0 | 65 | 0 | 0 | 0 | 65 (55 phase tasks plus 10 F tasks) |
| W1 | 51 (50 without F) | 18 | 1 | 0 | 70 (69 without F) |
| W2 | 1 | 52 | 3 | 21 | 77 |
| W3 | 0 | 31 | 3 | 30 | 64 |
| W4 | 0 | 0 | 0 | 26 | 26 |
| W5 | 0 | 0 | 0 | 32 | 32 |
| **Total** | **117** | **101** | **7** | **109** | **334** |

- Open: W1 has only WS-12.3 left to build (part D fix round, then E1, E2 and E4; E3 and E5 in re-review). The F tasks WS-12.F3 (held) and WS-05.F2 (held; it may land only after the live runs are green) and WS-13.F3 (new) are not in the tracker. W2 76 open, W3 64 open. W4 and W5 (58) come after, per owner.
- Pending held patches: 104 files in `exec-state/pending/`. [ls pending]
- **Held since 09:06:** WS-17.12, WS-03.8, WS-08.9 (W3); WS-15.7, WS-16.5 (W2); WS-12.F3 and WS-05.F2 (W1).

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

11. **Machine tip for a new cloud VM:** run `echo 16384 > /sys/fs/cgroup/cpu/docker/cpu.shares`. Without it, Kafka test containers start too slowly under load. [owner or controller, 09:06 UTC]

## 3. What is running now (the controller's lane table, `w123/lanes.txt`, and the tracker's in-progress rows)

| Task | Worktree | Workflow run | Wave | State |
|---|---|---|---|---|
| WS-12.3 part D (fix round) | `lexm` | `wf_befaa9fb-242` | W1 | Being built; lands on the branch. Last W1 build task. |
| WS-12.3-E items E3 and E5 (lexicon load time and speed) | `lexe` | `wf_31ec9e5c-243` | W1 | In re-review. Join with part D; items E1, E2 and E4 follow. |
| WS-05.F2 | `ws05f2`; live runs in `w1live` | `wf_f4080582-e97` | W1 | Held. Unit part verified; the live checklist (dev steps 2 to 4 done or running, then step 5, then strict) is in `reports/WS-05.F2-report.md`. Not in the tracker. |
| WS-13.F3 (new, W1) | patch in `pending/` | not in lanes.txt | W1 | Fix for the notification refusal of the test addresses (live run). Two-lens review running. Not in the tracker. |
| WS-11.7 | `ws117` | `wf_efa4c3ec-7a6` | W2 | Hold (thread ownership on the chat, history, batch and WebSocket paths). |
| WS-15.9 | `ws159` | `wf_d815c098-a6d` | W2 | Hold. Next: WS-15.10 and the new WS-15.F1. |
| WS-16.6 | `ws166` | `wf_2b5eaedd-d73` | W2 | Hold. Next: WS-16.7. |
| WS-04.11 | `ws0411` | `wf_049d18bf-779` | W3 | Hold. |
| WS-08.10 | `ws0810` | `wf_c4bd0b1e-13f` | W3 | Started. Hold. Next: WS-08.11. |
| WS-17.13 | `ws1713` | `wf_579109c0-088` | W3 | Hold. Next: WS-17.14, which also takes a new rule: a message with the role `user` only from the patient or a service acting for them. |
| WS-15.F1 (new, W2, after WS-15.9) | not yet started | not yet started | W2 | D-06 watch window for the therapy safety check-in: it ends only when both 3 user turns and 30 minutes have passed. Not in the tracker. |
| WS-10.F1 (new, W2) | not yet started | not yet started | W2 | LangGraph checkpoint tables show the node name `crisis_handler` beside a thread id with the user id: use a keyed hash or neutral node names. Not in the tracker. |

Held since 09:06: WS-17.12, WS-03.8, WS-08.9 (W3); WS-15.7, WS-16.5 (W2); WS-12.F3 and WS-05.F2 (W1). Held since 08:11: WS-10.10 (W2).

## 4. Held patches (built and reviewed, not on the branch)

Sources: tracker notes, `plan/W2-order.md` section 5, `plan/W3-order.md` section 6, readiness files, ledger.

**Held since 09:06:** WS-17.12, WS-03.8, WS-08.9 (W3); WS-15.7, WS-16.5 (W2); WS-12.F3 and WS-05.F2 (W1). WS-05.F2 may land only after its live runs in dev and strict are green on the final word list (checklist: `reports/WS-05.F2-report.md`). WS-11.5's patch is corrected (`solace.v1` in NOT_TOPICS).

**Held since 08:11:** WS-10.10 (`pending/WS-10.10.patch`, W2).

**Held since 06:02:** WS-05.12 (W3), WS-05.22 (W1), WS-04.10 (W3), WS-08.8 (W3), WS-12.F2 (W1). Corrected at 08:11: `pending/WS-14.15.patch` and `pending/WS-14.16.patch` (the error-text wrapper is gone), and `pending/WS-10.11.patch` (the real ServiceRuntime in its stand-in).

**Held since 05:15:** WS-16.4 (W2) and WS-17.11 (W3).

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

**Until W1 closes (WS-12.3 left to build; WS-13.F3 in review; WS-05.F2 and WS-12.F3 held):**
1. The 10:16 commit (controller): the W3 and W2 holds listed in section 1, the WS-13.F3 patch when reviewed, `wip/` via `save-state.sh`, and the docs.
2. WS-12.3: finish part D's fix round and E1, E2, E4; E3 and E5 finish re-review; then close and land.
3. The safety chain 12.6 to 12.11 lands together (held). WS-12.9's two file deletions land with it.
4. Land WS-12.6, WS-16.F2 and WS-13.F3, then the chat stack in the order of section 4 (WS-11.3 last, with WS-10.16). Repeat the landing rehearsal (`stack.sh`, `w1land.sh`) on the real landing and run the full suites on the joined code before landing.
5. The live checks on the final word list: `tests/e2e/test_crisis_alert_e2e.py` (8 cases) and all of `tests/e2e` in dev, step 5 (phrase recall), then the strict profile. Then WS-05.F2 lands last.
6. W1 barrier (E1 to E8), run here.
7. To-do at the W1 close: update the wording of DECISIONS.md D-05, D-06, D-21, D-22, D-28 and D-29. They still say sign-off before go-live; the 10:45 UTC ruling moved it to after the launch.

**Then W2 (76 open):** running: WS-11.7, WS-15.9, WS-16.6. Held: WS-10.10, WS-15.7, WS-16.5, WS-15.5, WS-02.9, WS-17.9, WS-08.5, WS-08.6, WS-10.13, WS-10.14, WS-10.16, WS-15.6, WS-08.7, WS-05.10, WS-16.4. New: WS-15.F1 (after WS-15.9) and WS-10.F1. Critical path (`W2-order.md`): 09.7, 09.8, 04.8, 10.10, 11.7, 11.8, 11.9, 11.10, 11.13, 11.15. WS-06.F3 (move `CrisisPublishRetrier` into `solace_events`) before therapy and diagnosis go live; its brief is **not confirmed**. One full stack at a time.

**Then W3 (64 open):** running: WS-04.11, WS-08.10, WS-17.13. Held: WS-17.12, WS-03.8 (W3), WS-08.9, WS-03.7 with WS-05.13, WS-06.11, WS-14.13, WS-14.16, WS-13.14, WS-18.12, WS-17.11, WS-05.12, WS-04.10, WS-08.8, WS-09.9 to 09.11. For the W3 landing: `AUDIT_HMAC_KEY` is needed in the set-up of tests that start an audited service, and databases made before WS-09.10 must be recreated (`handoffs.md`).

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
