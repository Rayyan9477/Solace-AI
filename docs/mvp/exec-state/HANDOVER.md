# HANDOVER: Solace-AI MVP program (read this first)

Written by the scribe agent, documentation only. Updated for 2026-12-24 at about 01:15 UTC. Each fact names its source in brackets. Anything I could not confirm is marked **not confirmed**.

## 1. Where things stand (03:26 UTC, 2026-12-24)

- **Branch:** `claude/sleepy-bell-1va8qc`. HEAD is `04504e8` (the latest commit). `main` is `1a720d3` and must not be touched without the owner. Whether the branch is pushed is **not confirmed**. [git log]
- **Commit rule:** at most one commit an hour unless urgent; the controller commits. [owner rule]
- **Uncommitted in the main tree** (the controller's files; they go into the next commit): the scribe's three files, the controller scripts (including the new `stack.sh`), `wip/`, and the modified `CLAUDE.md`, `docs/mvp/*`, `services/diagnosis_service/*`, `src/solace_infrastructure/runtime/*`, `tests/bootstrap/*`. [git status]
- **Agents and worktrees are alive.** They are gone only when this session's machine is gone. Check `ps` and `docker ps` before you start a lane, and run one check at a time. Worktrees are not durable copies: the patches in `exec-state/wip/` and `exec-state/pending/` are.
- **New tool (03:20): `controller/stack.sh`** builds a worktree from the branch plus the held patches in landing order. First rehearsal: 18 held memory and privacy patches apply without a conflict on today's branch, and the memory suite passes (2147). WS-09.17 needs WS-09.8 under it. [controller]
- **Tool fix (03:00):** `check-hold.sh` refuses to hold when a test group stopped while loading. [controller]
- **Deadline:** W1 to W3 engineering by 2026-12-25 19:00 UTC, quality first. [owner, 10:55 UTC on 2026-12-23]

Counts per wave, from the task rows in `docs/mvp/TRACKER.md` (334 rows, by section header). W1 without the F tasks is 50 of 69 done.

| Wave | Done | Built and reviewed, held (review) | Being built (in-progress) | Not started (todo) | Total |
|---|---|---|---|---|---|
| W0 | 65 | 0 | 0 | 0 | 65 (55 phase tasks plus 10 F tasks) |
| W1 | 51 (50 without F) | 15 | 2 | 2 | 70 (69 without F) |
| W2 | 1 | 43 | 6 | 27 | 77 |
| W3 | 0 | 20 | 5 | 39 | 64 |
| W4 | 0 | 0 | 0 | 26 | 26 |
| W5 | 0 | 0 | 0 | 32 | 32 |
| **Total** | **117** | **78** | **13** | **126** | **334** |

- Open: W1 19 task rows (15 held, 2 running, 2 not started), plus the barrier tasks WS-05.F2, WS-12.F2 and WS-12.F3, which are not in the tracker. W2 76 open, W3 64 open. W4 and W5 (58) come after, per owner.
- Pending held patches: 77 files in `exec-state/pending/`. [ls pending]
- **Finished clean, waiting for the controller's check** (the tracker still shows them in-progress): WS-10.13 (W2) and WS-14.13 (W3, the shared erasure consumer).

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

## 3. What is running now (`wip/README.md` and the tracker's in-progress rows)

| Task | What it does | Worktree | Patch, base or start point | Notes |
|---|---|---|---|---|
| WS-12.3 | Crisis lexicon v1: `screen_text`, the 200+ phrase set, the clinical record | `lexm` | `wip/WS-12.3-D.patch` (merge `47cd71d` plus part D), base `7a9fb1c` | W1. Part D: the third full test run is over 90 percent. Then its review, then the closing batch in `briefs/WS-12.3-E-brief.md` (first-person danger forms, one false CRITICAL SI-END-IT-INTENT, start-up load time by digest; ruled, not built). Then it closes and lands. |
| WS-12.10 | The IF-06 `/check` contract: turn id, mapped session id, categories and shared resource | `ws1210` | see `wip/README.md` | W1. Running. WS-12.11 follows it. |
| WS-10.10 | Durable, encrypted Postgres checkpointer with TTL, prune and erasure | `orc8` | `wip/WS-10.10.patch`, base `481d315` | W2. On the full chat stack. |
| WS-10.14 | Progress updates reach therapy; active treatment is honoured | `ws1014` | `wip/WS-10.14.patch`, base `29db609` | W2. In a closing round. Owns `langgraph/aggregator.py` too (ruling in the ledger). |
| WS-15.6 | Crisis replies report the real phase, list the shared resources and never fail on session errors | `ws156` | see `wip/README.md` | W2. Running. |
| WS-16.4 | Self-harm symptoms and LLM-reported ideation raise the turn's risk | `ws164` | `wip/WS-16.4.patch`, base `93a0896` | W2. On the reviewed WS-16.3 tree. |
| WS-08.7 | Registration answers 202 for every address and validates with one model | `ws087` | see `wip/README.md` | W2. Running. |
| WS-17.11 | Memory erasure completes for every store and runs from `user.deleted` | `ws1711` | see `wip/README.md` | W3. Started. |
| WS-14.16 | Consent gate inputs and the account chain | `ws1416` | see `wip/README.md` | W3. On the held account chain plus WS-06.11. |
| WS-13.14 | Erasure: delivery records deleted, crisis episodes pseudonymized (D-24) | `ws1314b` | see `wip/README.md` | W3. Started. |
| WS-03.8 | Per-environment SOPS and age secrets rendered into root-only tmpfs files, rotation | `ws038` | see `wip/README.md` | W3. Started. |

Finished clean, waiting for the controller's check: WS-10.13 (`orc7`) and WS-14.13 (`ws1413`, on the reviewed WS-06.11 tree).

Held since 03:07: WS-12.9 (W1, safety chain, joined with the final WS-12.7 in `ws129b`) and WS-10.16 (W2, lands with the W1 orchestrator stack).

Not yet started: WS-12.11 (todo, after WS-12.10) and WS-05.22 (todo, after the lexicon closes).

## 4. Held patches (built and reviewed, not on the branch)

Sources: tracker notes, `plan/W2-order.md` section 5, `plan/W3-order.md` section 6, readiness files, ledger.

**Held since 03:07:** WS-12.9 (`pending/WS-12.9.patch`, W1; the safety chain 12.6 to 12.11) and WS-10.16 (`pending/WS-10.16.patch`, W2; lands with the W1 orchestrator stack, because WS-12.10 needs its contract file).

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

**Until W1 closes (19 rows open, plus the barrier tasks):**
1. The next commit (controller): the WS-12.9 and WS-10.16 holds (already in the pending folder); the finished WS-10.13 and WS-14.13 after their check; `wip/` via `save-state.sh`; and the docs.
2. WS-12.3: the third full run of part D (over 90 percent), its fixes, then its review, then the closing batch in `briefs/WS-12.3-E-brief.md`; close and land.
3. WS-12.10 is running; then WS-12.11. WS-12.9 is held with the safety chain 12.6 to 12.11; its two file deletions land with that chain.
4. Land WS-12.6 and WS-16.F2. Then the chat stack in the order of section 4, WS-11.3 last. WS-10.16 lands with the orchestrator stack.
5. WS-05.22 after the lexicon closes. Then the barrier tasks WS-05.F2, WS-12.F2 and WS-12.F3.
6. W1 barrier (E1 to E8), run here. Use `controller/stack.sh` to rehearse the held stack on the branch first.
7. To-do at the W1 close: update the wording of DECISIONS.md D-05, D-06, D-21, D-22, D-28 and D-29. They still say sign-off before go-live; the 10:45 UTC ruling moved it to after the launch.

**Then W2 (76 open):** running: WS-08.7, WS-10.10, WS-10.14 (closing round), WS-15.6, WS-16.4 on the reviewed WS-16.3 tree. Finished clean, awaiting the check: WS-10.13. Held: WS-15.5, WS-02.9, WS-17.9, WS-08.5, WS-08.6, WS-10.16. Critical path (`W2-order.md`): 09.7, 09.8, 04.8, 10.10, 11.7, 11.8, 11.9, 11.10, 11.13, 11.15. WS-06.F3 (move `CrisisPublishRetrier` into `solace_events`) before therapy and diagnosis go live; its brief is **not confirmed**. One full stack at a time.

**Then W3 (64 open):** running: WS-03.8, WS-17.11, WS-13.14, WS-14.16 (account chain plus WS-06.11). Finished clean, awaiting the check: WS-14.13. Held: WS-03.7 with WS-05.13, WS-06.11, WS-09.9 to 09.11 (the memory and privacy patches that `stack.sh` rehearsed). 04.10 after 03.7 (needs 09.9, 09.10 and 09.11). 05.12 and 14.19 are ready. The full stack is the bottleneck for 04.10, 04.11, 05.15 and 05.16.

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
