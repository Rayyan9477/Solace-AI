# HANDOVER: Solace-AI MVP program (read this first)

Written by the scribe agent, documentation only. Updated for 2026-12-24 at about 01:15 UTC. Each fact names its source in brackets. Anything I could not confirm is marked **not confirmed**.

## 1. Where things stand (17:39 UTC, 2026-12-24)

- **Branch:** `claude/sleepy-bell-1va8qc`. Pushed: `dc80962` (W1 landing, step 1: crisis lexicon v1 parts A to D with WS-12.6 to 12.11, 16.F2, 10.2 to 10.8, 10.16, 11.2 to 11.5, 05.22, 12.F2, 12.F3, 13.F3, 05.F2) and `250c5e9` (W2 landing, step 1). `main` is `1a720d3` and must not be touched without the owner; merging to `main` and the pull request stay with the owner. [git log; controller]
- **W2 landing, step 1 (`250c5e9`):** the controller reports 55 reviewed W2 tasks (contracts, encryption, memory, and more), 27,531 tests passed on the joined tree. The tracker shows 54 W2 rows done (WS-15.22 was done before the landing); the difference from 55 is **not confirmed**. Use the tracker.
- **Correction, recorded openly:** `250c5e9` had 3 red cases in `tests/clinical/test_ws12_f2_clinical_record.py`, because the joined run left `tests/clinical` out. The clinical record described three gaps as open that WS-10.10, WS-15.4 and WS-15.5 had closed. The fix is in the working tree (142 passed) and goes into the next commit. **Known red until the lexicon's step 2:** therapy `test_danger_to_others_is_flagged`. [controller]
- **WS-12.3 stays open:** step 2 is part D round 3 with E1 and E2 as one lexicon commit, then the live runs (dev, strict, phrase recall). Then v1 is frozen for W1; later wordings go to WS-12.F5 (v1.1, before launch). [controller]
- **Live runs:** the W1 live runs run in worktree `w1final` under `stack.lock`, after the final lexicon. [controller]
- **Docker Hub refuses sign-in from this VM since about 16:50 UTC.** `build-local.sh` takes the same digest from `mirror.gcr.io`. Image builds and compose runs depend on that. [controller]
- **Owner, 17:20 UTC:** use a swarm of agents, both Opus and Sonnet. [owner, via controller]
- **Owner (13:41 UTC):** clinician names and AWS details come at the end of W5. Full speed without compromise on quality. Owner go-ahead (about 12:09 UTC): finish the word list, land W1 on the working branch, then W2 and W3. [owner, via controller]
- **Commit rule:** at most one commit an hour unless urgent; the controller commits. [owner rule; controller]
- **Uncommitted in the main tree** (the controller's files; they go into the next commit): the scribe's three files, the controller scripts, `wip/`, the working-tree fix to `tests/clinical`, and the modified `CLAUDE.md`, `docs/mvp/*`, `services/*`, `src/*` and `tests/*` files listed by `git status`. [git status]
- **Agents and worktrees are alive.** They are gone only when this session's machine is gone. Check `ps` and `docker ps` before you start a lane, and run one check at a time. Worktrees are not durable copies: the patches in `exec-state/wip/` and `exec-state/pending/` are.
- **Lane table:** `/tmp/claude-0/s/817651089420/scratchpad/w123/lanes.txt` (copied into section 3).
- **Deadline:** W1 to W3 engineering by 2026-12-25 19:00 UTC, quality first. [owner, 10:55 UTC on 2026-12-23]

Counts per wave, from the task rows in `docs/mvp/TRACKER.md` (334 rows, by section header).

| Wave | Done | Built and reviewed, held (review) | Being built (in-progress) | Not started (todo) | Total |
|---|---|---|---|---|---|
| W0 | 65 | 0 | 0 | 0 | 65 (55 phase tasks plus 10 F tasks) |
| W1 | 69 | 0 | 1 | 0 | 70 (WS-12.3 open) |
| W2 | 54 | 1 | 10 | 12 | 77 |
| W3 | 1 | 45 | 2 | 16 | 64 |
| W4 | 0 | 0 | 0 | 26 | 26 |
| W5 | 0 | 0 | 2 | 30 | 32 |
| **Total** | **189** | **46** | **15** | **84** | **334** |

- Open: WS-12.3 (part D round 3, E1 and E2 as one lexicon commit, then the live runs). WS-12.F5 (v1.1 wordings, before launch) follows. W2 23 open, W3 63 open. W4 and W5 (58) come after, per owner.
- Pending patches: 118 files in `exec-state/pending/`. Of these, 27 are W1 history and 53 are W2 history (section 4). Keep them as history; do not apply them again. [ls pending]
- **Held since 15:56 (controller):** WS-08.13 with WS-08.21 and WS-18.F1 (W3). **Reviewed clean, in the hold check:** WS-10.15 (W2).
- **New lanes:** WS-05.11, WS-08.14, WS-10.F1, WS-11.9, WS-11.11, WS-11.12, WS-18.15 and WS-18.18 (W2, W3 and W5 as listed in section 3), and a read-only check of the 58 W4 and W5 briefs. 39 finished W3 patches are joined without a conflict in worktree `w3final`; the joint run is still to do. [controller]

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

11. **Machine tip for a new cloud VM:** run `echo 262144 > /sys/fs/cgroup/cpu/docker/cpu.shares` (it replaces 16384). Without it, Kafka test containers and the lexicon load start too slowly under load; at the 262144 weight the strict `/ready` case passed twice. [owner or controller, 09:06 UTC]

## 3. What is running now (the controller's lane table, `w123/lanes.txt`, and the tracker's in-progress rows)

| Task | Worktree | Workflow run | Wave | State |
|---|---|---|---|---|
| WS-12.3 part D, round 3 | `lexm` | `wf_befaa9fb-242` | W1 | Next. Lands as one lexicon commit with E1 and E2. |
| WS-12.3-E items E1 and E2 | `lexe1` | `wf_27b75192-a45` | W1 | Joined with part D as one lexicon commit; then the live runs. |
| W1 live runs (dev, strict, phrase recall) | `w1final` (under `stack.lock`) | - | W1 | After the final lexicon. |
| WS-15.9 | `ws159` | `wf_d815c098-a6d` | W2 | Hold. Next: WS-15.10 and WS-15.F1. |
| WS-16.7 | `ws167` | `wf_a265fe65-4d7` | W2 | Hold. Joined with `ws1610`; then WS-16.8 with WS-16.9 as one run. |
| WS-16.10 and WS-16.11 (one run) | `ws1610` | `wf_28958674-48a` | W2 | Hold. Joined with `ws167`. Then WS-16.13 with WS-16.14. |
| WS-11.8 | `ws118` | `wf_234dbd82-ec9` | W2 | Hold. Next: WS-11.9. |
| WS-11.9 | `ws119` | `wf_95a959f9-4e2` | W2 | Join with `ws118`, `ws1111` and `ws1112`, hold. Next: WS-11.10 (needs WS-16.7). |
| WS-11.11 | `ws1111` | `wf_ab47e1f2-fee` | W2 | Join, hold. Next: WS-18.8. |
| WS-11.12 | `ws1112` | `wf_848c6f96-c0b` | W2 | Join, hold. Next: WS-11.14, then WS-11.16 with WS-11.17. |
| WS-05.11 | `ws0511` | `wf_c8f16dac-051` | W2 | Hold. May hold `stack.lock`. |
| WS-10.F1 (checkpoint node names and the user id) | `ws10f1` | `wf_08f98fa9-b6c` | W2 | Hold. Then the W2 landing step 2. Not in the tracker. |
| WS-10.15 | `ws1015` | `wf_1f2cd555-bff` | W2 | Reviewed clean; in the hold check. |
| WS-06.12 | `ws0612` | `wf_4a28bf68-986` | W3 | Hold. Next: WS-05.14. |
| WS-08.14 | `ws0814` | `wf_dae8a1bf-f0f` | W3 | Hold. Next: WS-08.16. |
| WS-08.13 and WS-08.21 (one run) | `ws0813` | `wf_848f5a57-723` | W3 | Held since 15:56. |
| WS-18.F1 (access audit for personality) | `ws18f1` | `wf_9430d613-89a` | W3 | Held since 15:56. |
| WS-14.F3 (repeated erasure) | `ws14f3` | `wf_2a75f8da-fbc` | W3 | Hold. Brief in `briefs/`. |
| WS-18.15 (W5) | `ws1815` | `wj4q33f7o` (`wf_5fe3c3b5-6fe`) | W5 | Hold until W3 closes. Next: WS-18.16. |
| WS-18.18 (W5) | `ws1818` | `wf_975ff536-442` | W5 | Hold until W3 closes. Next: WS-18.19. |
| W4 and W5 readiness (58 briefs, read-only) | - | `wf_56cf5fb8-d03` | W4, W5 | Copy the output into `briefs/W4-W5-readiness.md` and `plan/W4-W5-order.md`. |
| W3 join (39 finished patches) | `w3final` | - | W3 | Without a conflict. Run `w2final.sh w3final` when the load allows, then land W3 step 1. |
| WS-12.F4 (new, after W3) | not yet started | not yet started | after W3 | Faster lexicon load at service start, or start-up probes of at least 120 s. Not in the tracker. |
| WS-12.F5 (new, before launch) | not yet started | not yet started | W1 follow-up | v1.1 wordings, after v1 is frozen for W1. Not in the tracker. |
| WS-15.F1 (new, W2, after WS-15.9) | not yet started | not yet started | W2 | D-06 watch window for the therapy safety check-in. Not in the tracker. |
| WS-14.F4 and WS-09.F4 (new, W3) | not yet started | not yet started | W3 | Account links and erasure; event type option for `audit_phi_access`. Recorded in `ledger/handoffs.md`. |

## 4. Held patches (built and reviewed, not on the branch)

Sources: tracker notes, `plan/W2-order.md` section 5, `plan/W3-order.md` section 6, readiness files, ledger.

**Landed patches kept as history (do not apply them again):** `pending/` still holds the patches of tasks now on the branch. W1 (27 files): WS-05.22, WS-05.F2, WS-10.2, WS-10.3, WS-10.4, WS-10.5, WS-10.6, WS-10.7, WS-10.8, WS-10.16, WS-11.2, WS-11.3, WS-11.4, WS-11.5, WS-12.6, WS-12.7, WS-12.8, WS-12.9, WS-12.10, WS-12.11, WS-12.F2, WS-12.F3, WS-13.F3, WS-16.F2, WS-12.3-A, WS-12.3-B, WS-12.3-C. W2 (53 files, from the tracker's done rows that still have a pending file): WS-02.8, WS-02.9, WS-04.8, WS-04.9, WS-05.10, WS-08.1, WS-08.2, WS-08.3, WS-08.4, WS-08.5, WS-08.6, WS-08.7, WS-09.6, WS-09.7, WS-09.8, WS-10.10, WS-10.11, WS-10.12, WS-10.13, WS-10.14, WS-10.16, WS-11.6, WS-11.7, WS-14.10, WS-14.11, WS-14.12, WS-15.12, WS-15.3, WS-15.4, WS-15.5, WS-15.6, WS-15.7, WS-15.8, WS-16.2, WS-16.3, WS-16.4, WS-16.5, WS-16.6, WS-17.3, WS-17.4, WS-17.5, WS-17.6, WS-17.7, WS-17.8, WS-17.9, WS-18.10, WS-18.11, WS-18.3, WS-18.4, WS-18.5, WS-18.6, WS-18.7, WS-18.9. Only WS-12.3 part D (`wip/WS-12.3-D.patch`, round 3) and the lexicon batch E1 and E2 are still to land.

**Held since 14:08:** WS-08.11 with WS-08.12, WS-17.14 and WS-12.12 (W3).

**Held since 13:16:** WS-05.14 (W3), WS-14.19 with WS-14.22 (`pending/WS-14.22.patch`), WS-14.18 with WS-14.20 (`pending/WS-14.18.patch`). **Held since 14:08:** WS-14.F3 and WS-18.F1 (W3, briefs in `briefs/`); WS-08.13 with WS-08.21 is running on the joined user-service work.

**Held since 12:16:** WS-14.17 (W3) and WS-16.6 (W2).

**Held since 11:07:** WS-04.11 and WS-17.13 (W3).

**Held since 10:10:** WS-13.F3 (`pending/`, W1) and WS-08.10 (W3).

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

**Until W1 closes (only WS-12.3 is open):**
1. The next commit (controller): the working-tree fix to `tests/clinical` (142 passed), `wip/` via `save-state.sh`, and the docs.
2. WS-12.3 step 2: part D round 3 with E1 and E2 as one lexicon commit. Then the live runs in dev, strict and the phrase-recall suite (920 phrases) in `w1final`, with few lanes running. Then v1 is frozen for W1, and the therapy case `test_danger_to_others_is_flagged` turns green.
3. Close WS-12.3. WS-12.F5 (v1.1, before launch) is a later task, not a W1 gate.
4. W1 barrier (E1 to E8), run here.
5. To-do at the W1 close: update the wording of DECISIONS.md D-05, D-06, D-21, D-22, D-28 and D-29. They still say sign-off before go-live; the 10:45 UTC ruling moved it to after the launch.

**W2 (23 open):** the W2 landing step 2 follows WS-10.F1 and the held tasks. Running or in hold: WS-15.9, WS-16.7, WS-16.10 and WS-16.11, WS-11.8, WS-11.9, WS-11.11, WS-11.12, WS-05.11, WS-10.F1, WS-10.15 (in the hold check). Critical path (`W2-order.md`): 09.7, 09.8, 04.8, 10.10, 11.7, 11.8, 11.9, 11.10, 11.13, 11.15. WS-06.F3 (move `CrisisPublishRetrier` into `solace_events`) before therapy and diagnosis go live; its brief is **not confirmed**. One full stack at a time.

**W3 (63 open):** the 39 finished patches are joined in `w3final`; the joint run is still to do, then the W3 landing step 1. Held or running: WS-08.13 with WS-08.21, WS-18.F1, WS-06.12, WS-08.14, WS-14.F3 and the others in `pending/`. For the W3 landing: `AUDIT_HMAC_KEY` is needed in the set-up of tests that start an audited service, and databases made before WS-09.10 must be recreated (`handoffs.md`).

**W4, W5 and AWS:** the 58 W4 and W5 briefs are being checked read-only (lane `wk49g34a2`). Then W4 (26) and W5 (32), and AWS, after W3 engineering, per owner. The on-call clinician names and the AWS details come at the end of W5. Merging to `main` and the pull request stay with the owner.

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
- The baseline case `services/safety_service/tests/test_events.py::TestSafetyEventPublishing::test_no_events_emitted_without_publisher` (B-1) is **cleared by WS-12.6** (CLAUDE.md, 2026-12-24).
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
