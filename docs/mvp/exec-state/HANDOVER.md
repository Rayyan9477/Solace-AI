# HANDOVER: Solace-AI MVP program (read this first)

## READ FIRST: agents stopped by the weekly usage limit (2026-12-24, 21:00 UTC; it resets 2026-12-29 02:00 UTC)

**Update 21:10 UTC: the agents work again.** All lanes of the table were restarted or go on (`tools/cloud/controller/lanes.txt`); the table is the fallback if the limit comes back.

All new subagents failed with "weekly limit" from about 20:57 to 21:05 UTC. Nothing is lost: every worktree is in `wip/full/<worktree>.patch`, self-contained (see `wip/full/README.md` for its base commit and how to restore it).
**A lane result of `clean` with `lenses: 0`, or of `blocked` with `impl: null`, means that its reviewers or its implementer never ran. It is not a review.**

| Work | Worktree (patch in wip/full) | Exact state | Next step |
|---|---|---|---|
| WS-12.3 final lexicon round (W1) | lexfin | implementer cut off after 23 minutes; the 22 points are in `wip/lexicon/lex-final-findings.json`, the reference versions in `wip/lexicon/ref-*.patch` (on 250c5e9) | restart `fix-lane.js` with the rule in the ledger entry of 20:35, then W1 landing step 2, live runs, W1 barrier |
| W3 landing step 1 (41 tasks, 14.F3, 18.F1) | none | **landed 2026-12-24, 21:25 UTC** | nothing |
| WS-11.8, 11.12, 05.11 | ws118, ws1112, ws0511 | reviewed clean; hold check running or queued | hold, W2 step 2 |
| WS-16.7 with 16.10 join | w2join | built, 3225 passed; **the review did not run** | review with two lenses |
| WS-15.10 | ws1510 | review done, findings open (one important); fix round did not run | fix round 1 |
| WS-15.9 closing round | ws159 | review done, 5 findings; fix round cut off | fix round, review |
| WS-11.9 | ws119 | review done; fix round 1 cut off | fix round, review |
| WS-10.F1 | ws10f1 | review done; fix round 1 cut off | fix round, review |
| WS-08.14 | ws0814 | fix round 1 done, second review partly done | finish the review |
| WS-16.8 with 16.9 | ws168 | implementer cut off | go on from the worktree |
| WS-11.14 with 11.F2, WS-05.15, WS-17.17 with 17.18 | ws1114, ws0515, ws1717 | drafts only | restart the lanes on these worktrees |

The three cases of `test_mvp_160_ready_and_refused_chat.py` were never red from load: the test gave the chat service no audit key. Fixed, 3 passed.
The lane arguments are in the ledger, in `tools/cloud/controller/lanes.txt` and in the workflow scripts beside it.


Written by the scribe agent, documentation only. Updated for 2026-12-24 at about 01:15 UTC. Each fact names its source in brackets. Anything I could not confirm is marked **not confirmed**.

## 1. Where things stand (12:35 UTC, 2026-12-25)

- **Branch:** `claude/sleepy-bell-1va8qc`. Pushed: `337e49c` (12:24 UTC; HEAD). `main` is `1a720d3`; do not touch it without the owner. [git log; controller]
- **Counts (tracker, 12:28 UTC):** done 230 of 334 (W0 65, W1 69 of 70, W2 55 of 77, W3 41 of 64); held (review) 51; in progress 9; not started 44. Pending patches: 162 files in `exec-state/pending/`. The tracker still shows WS-12.3 in progress; the controller updates it at landing. [tracker; ls pending]
- **WS-12.3 (word list v1): built, reviewed and closed.** All 7 findings of the last round are closed, then an independent review (3 corrections, clinical record only). `tests/clinical` 10,483 passed. [controller]
- **W1 candidate:** worktree `w1cand` (branch plus the word list) with the patch `d/lex-r3.patch`. Every suite that uses the list is green on it. The dev live run of `w1cand` is under way (60 passed, 1 expected failure so far), then the phrase recall. After that, W1 landing step 2 lands on the session branch. [controller]
- **Rulings:** the strict live run and the staging smoke run once, on the joined W1+W2+W3 tree. Classes of danger wording that v1 does not read go into WS-12.F5 (brief written; before the launch). [controller]
- **Joined tree `w3s3`:** all held W2 and W3 work, plus WS-15.13 with WS-15.16 (therapy erasure, encrypted session blobs), joined there; the therapy delete route is fixed too. No expected failure of W1 to W3 is left in `tests/e2e` or `tests/contracts`. The full regression of `w3s3` is running (`w3s3-out`). [controller]
- **New base for new lanes:** worktree `w4s4` = `w3s3` plus all held W4 and W5 tasks. [controller]
- **Owner:** weekly usage is no longer a limit; keep other tasks going when something needs the owner. Dates: W1 on 25 December (evening, Pakistan time), W2 on 26, W3 on 27. Clinician names and AWS details come at the end of W5. Full speed without compromise on quality; use a swarm of Opus and Sonnet agents. [owner, via controller]
- **Resuming:** `wip/full/` holds self-contained patches of every running lane. A lane result with lenses 0 or impl null is not a review. [controller]
- **Commit rule:** at most one commit an hour unless urgent. [owner rule]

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

## 3. What is running now

The live list, worktrees and run ids are in `docs/mvp/exec-state/tools/cloud/controller/lanes.txt` (copied by `save-state.sh`) and in the ledger. At 12:35 UTC the controller reports:
- **New lanes (from `w4s4`):** WS-12.F4 (fast load of the word list; brief written; `wf_75d56fd3-b25`); WS-07.11 (second factor for staff in every service; `wf_03cf9d52-cbf`).
- **WS-09.15** (last W3 task; last review; `wf_320750fd-2df`, `ws0915`).
- **WS-03.9 with WS-03.16** (W4).
- **WS-08.F1** (lost second factor; `wf_0bb1852a-332`, `ws08f1`).
- **WS-16.16 with WS-16.17** (W5; last round; `wf_423ae655-20f`, `ws1616`).
- **Full regression of `w3s3`** (`w3s3-out`).
- **W1 dev live run of `w1cand`**, then the phrase recall.

Next (controller): the `w1cand` live run and the phrase recall; W1 landing step 2 on the session branch; the strict live run and the staging smoke on the joined W1+W2+W3 tree; the W1 barrier; then W2 and W3 land together from `w3s3`; then W4 and W5. WS-08.F1 must be built before the pilot.

## 4. Held patches (built and reviewed, not on the branch)

Sources: tracker notes, `plan/W2-order.md` section 5, `plan/W3-order.md` section 6, readiness files, ledger.

**Landed patches kept as history (do not apply them again):** `pending/` still holds the patches of tasks now on the branch. W1 (27 files): WS-05.22, WS-05.F2, WS-10.2, WS-10.3, WS-10.4, WS-10.5, WS-10.6, WS-10.7, WS-10.8, WS-10.16, WS-11.2, WS-11.3, WS-11.4, WS-11.5, WS-12.6, WS-12.7, WS-12.8, WS-12.9, WS-12.10, WS-12.11, WS-12.F2, WS-12.F3, WS-13.F3, WS-16.F2, WS-12.3-A, WS-12.3-B, WS-12.3-C. W2 (53 files, from the tracker's done rows that still have a pending file): WS-02.8, WS-02.9, WS-04.8, WS-04.9, WS-05.10, WS-08.1, WS-08.2, WS-08.3, WS-08.4, WS-08.5, WS-08.6, WS-08.7, WS-09.6, WS-09.7, WS-09.8, WS-10.10, WS-10.11, WS-10.12, WS-10.13, WS-10.14, WS-10.16, WS-11.6, WS-11.7, WS-14.10, WS-14.11, WS-14.12, WS-15.12, WS-15.3, WS-15.4, WS-15.5, WS-15.6, WS-15.7, WS-15.8, WS-16.2, WS-16.3, WS-16.4, WS-16.5, WS-16.6, WS-17.3, WS-17.4, WS-17.5, WS-17.6, WS-17.7, WS-17.8, WS-17.9, WS-18.10, WS-18.11, WS-18.3, WS-18.4, WS-18.5, WS-18.6, WS-18.7, WS-18.9. Only WS-12.3 part D (`wip/WS-12.3-D.patch`, round 3) and the lexicon batch E1 and E2 are still to land.

**Held since 11:25 (controller, 12:35 UTC):** WS-15.13 with WS-15.16 (W3; therapy erasure and encrypted session blobs; joined into `w3s3`). WS-12.3 (the word list v1) is closed; its patch `d/lex-r3.patch` is in the W1 candidate `w1cand`, not in `pending/`.

**Held since 10:10 (controller, 11:25 UTC):** W4: WS-08.18 with WS-08.20 (password reset and change; clean after one fix round; hold check green).

**Held since 08:20 (controller and ledger, 10:10 UTC):** W3: WS-16.13 (clean after three fix rounds; joined into `w3s3` with WS-16.12 and WS-16.14). W4: WS-08.16 with WS-08.17 and WS-05.18a (two-step login; clean after two fix rounds). New small task WS-08.F1 (reset of a lost second factor): must be built before the pilot.

**Held since 06:15 (controller and ledger, 08:20 UTC):** WS-11.15 (W2) and the WS-15.9 redesign with its removal marker (W2; joined in `w3s3` with WS-15.11, WS-15.14 and WS-15.15). All W2 tasks are now held.

**Held since 04:08 (controller and ledger, 06:15 UTC):** WS-15.14 (W3), WS-16.8 with WS-16.9 (W2), WS-11.21 (W2), WS-11.16 with WS-11.17 and WS-11.19 (W2), WS-09.F5 (new), WS-05.F4 (W3; `pending/WS-05.F4.patch`), WS-16.14 with WS-16.12 (W3; `pending/WS-16.14.patch`), WS-08.15 with WS-12.14 (W4, early).

**Held since 00:10 (ledger, 04:08 UTC):** W2: WS-11.10, WS-11.14 with WS-11.F2, WS-15.11, WS-11.13. W3: WS-14.F4, WS-11.18, WS-11.20 with WS-05.16a, WS-05.15, WS-05.16, WS-15.15 with WS-15.23 (`pending/WS-15.15.patch`, held until W3 step 2). **Known red (proposed in the ledger, 04:04; not yet a ruling):** `tests/deploy/test_mvp_352_deploy_runbook.py::test_no_reply_passes_a_users_locale_yet` from WS-15.23 until WS-11.21.

**Held since 21:35 (controller, 00:10 UTC):** W2: WS-05.11, WS-11.9, WS-15.10, WS-17.17 with WS-17.18, the WS-16.7 and WS-16.10 join (reviewed), WS-10.F1. W3: WS-08.14, WS-09.F4. The W3 landing step 1 commit is `756e308` (43 reviewed W3 tasks).

**Held since 17:39:** W2: WS-10.15, WS-16.7, WS-16.10 (with WS-16.11), WS-11.11. W3: WS-06.12, WS-14.F3. W5: WS-18.15, WS-18.18, WS-18.19.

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
1. The next commit (controller): `dc654d7` is pushed; the next holds and the docs (`hourly.sh` adds every changed tracked file).
2. WS-12.3: the final lane (`lexfin`, 22 points, six reference versions as the floor). Then W1 landing step 2 (the joined lexicon), the live runs on `w1final`, and the W1 barrier (E1 to E8), run here. Then v1 is frozen for W1; the therapy case `test_danger_to_others_is_flagged` turns green.
3. WS-12.F5 (lexicon v1.1, before launch) is a later task, not a W1 gate.
4. To-do at the W1 close: update the wording of DECISIONS.md D-05, D-06, D-21, D-22, D-28 and D-29. They still say sign-off before go-live; the 10:45 UTC ruling moved it to after the launch.

**W2 (23 open):** the W2 landing step 2 follows WS-10.F1 and the held tasks. Running or in hold: WS-15.9, WS-15.10, WS-11.8, WS-11.9, WS-11.11, WS-11.12, WS-05.11, WS-10.F1, WS-16.8 with WS-16.9, the WS-16.7 and WS-16.10 join, WS-10.15, WS-18.8 (in hold check). Critical path (`W2-order.md`): 09.7, 09.8, 04.8, 10.10, 11.7, 11.8, 11.9, 11.10, 11.13, 11.15. WS-06.F3 (move `CrisisPublishRetrier` into `solace_events`) before therapy and diagnosis go live; its brief is **not confirmed**. One full stack at a time.

**W3 (63 open):** the W3 joint run in `w3final` finishes, then the W3 landing step 1. Held or running: WS-08.14, WS-06.12, WS-14.F3 and the rest of `pending/`. For the W3 landing: `AUDIT_HMAC_KEY` is needed in the set-up of tests that start an audited service, and databases made before WS-09.10 must be recreated (`handoffs.md`).

**W4, W5 and AWS:** the readiness files are in `exec-state/briefs/W4-W5-readiness.md` and `exec-state/plan/W4-W5-order.md`. W5 holds (WS-18.15, WS-18.18, WS-18.19) wait until W3 closes. Then W4 (26) and W5 (32), and AWS, per owner. The on-call clinician names and the AWS details come at the end of W5. Merging to `main` and the pull request stay with the owner.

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
