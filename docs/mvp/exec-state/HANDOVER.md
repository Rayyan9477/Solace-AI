# HANDOVER: Solace-AI MVP program (read this first)

Written by the scribe agent, documentation only. State at 15:15 UTC on 2026-12-25. Facts carry their source in brackets; anything not confirmed is marked **not confirmed**.

## 1. Where things stand (15:15 UTC, 2026-12-25)

- **Waves W0 to W3 are done and landed on the branch.** Tracker: 276 of 334 done (W0 65, W1 70, W2 77, W3 64). The landed tree equals the tested tree `4b6fbe8` (worktree `w3fix`) outside `docs/mvp`. Seven tasks (WS-05.13, WS-07.12, WS-09.16, WS-14.19, WS-14.20, WS-18.14, WS-10.9) had landed earlier inside other patches; only their status was missing and is now set. [controller; tracker]
- **Branch:** `claude/sleepy-bell-1va8qc`. Last pushed commit `06a7f98`. The hourly commit of the landing, 15:28 UTC, was **not pushed** when this was written. `main` is `1a720d3`; do not touch it, and do not merge or open a pull request, without the owner. [git log; controller]
- **Proof of the landing (controller):** full regression 42,531 cases in 45 suite runs, green except one worktree-only case. Strict live run: 128 passed, no expected failure. Phrase recall passed. Staging smoke: 35 passed. Strict privacy suite on the final tree: 11 passed. Independent review of the joins: 9 findings in three rounds, all closed test first.
- **Counts (tracker, 15:00 UTC):** done 276; held (review) 12; in progress 11; not started 35. Pending patches: 168 files in `exec-state/pending/`, the held W4 and W5 work. [tracker; ls pending]
- **Held for W4 and W5 (in `pending/`, all joined in worktree `w4b`, the base for new lanes):** WS-08.15 with WS-12.14; WS-08.16 with WS-08.17 and WS-05.18a; WS-08.18 with WS-08.20; WS-08.F1; WS-07.11; WS-03.9 with WS-03.16; WS-15.17; WS-16.16 with WS-16.17; WS-18.15; WS-18.18; WS-18.19. WS-03.14 (held 15:03 UTC). [controller]
- **Owner:** weekly usage is no longer a limit; keep other tasks going when something needs the owner. Dates given: W1 on 25 December (evening, Pakistan time), W2 on 26, W3 on 27. Use a swarm of Opus and Sonnet agents; full speed without compromise on quality. [owner, via controller]
- **Commit rule:** at most one commit an hour unless urgent; the controller commits. [owner rule]

## 2. How to resume in a new session

1. Read this file, the top entries of `docs/mvp/LOG.md`, `docs/mvp/TRACKER.md`, `docs/mvp/exec-state/tools/cloud/controller/lanes.txt` (the live lane list), and the last 250 lines of `exec-state/ledger/progress.md` (long lines; cut them).
2. `git status`, `git log --oneline -5`, then `ps` and `docker ps`. Check before starting any lane; run one check at a time.
3. If `.venv/bin/python` is missing: `bash scripts/cloud/setup.sh` (3 to 5 minutes). [CLAUDE.md]
4. Tests (CLAUDE.md): `export PYTHONPATH="$PWD:$PWD/src" ENVIRONMENT=test TELEMETRY_ENABLED=false`, then `.venv/bin/python -m pytest <path> -o "addopts=" -p no:logging -q`. At most four pytest processes at a time. Real infrastructure needs `SOLACE_REQUIRE_REALINFRA=1` and Docker on. Remove images by tag only.
5. Sync the shared venv only when no pytest runs: `uv pip sync --python .venv/bin/python --require-hashes requirements-dev.lock`. [ledger, WS-01.F5]
6. Machine tip: run `echo 262144 > /sys/fs/cgroup/cpu/docker/cpu.shares` in a new cloud VM. Without it, Kafka test containers and the lexicon load start too slowly under load. [controller]
7. **Rebuild a worktree from its base:** `git worktree add --detach <dir> <base>`, then `ln -s /home/user/Solace-AI/.venv <dir>/.venv`. `controller/lane-tree.sh` does both.
8. **Apply a saved patch:** in that worktree, `git apply --3way --index <patch>`. Check that the patch's base is on HEAD (`git merge-base --is-ancestor <base> HEAD`). `wip/full/` holds self-contained patches of every running lane; use it first.
9. **A lane result with lenses 0 or impl null is not a review.** [controller]
10. **Chains:** the next task of a chain starts on the reviewed tree of the one before, in its own worktree. Do not rebase onto a tree that has not been reviewed.
11. Controller scripts in `docs/mvp/exec-state/tools/cloud/controller/`:
    - `ready.py`: counts per wave and the ready tasks. It leaves out F tasks and the `fixing` status.
    - `lane.py`, `record.py`: read a finished lane's outcome; write its ledger entries, rulings, hand-offs and tracker row.
    - `hold.sh` (sourced function): records a task as held and saves `pending/<task>.patch`.
    - `check-hold.sh`: runs a lane's test groups and holds the task only if every group ran and passed.
    - `light-hold.sh`: the new hold check, which runs only the changed test files and the shared gates.
    - `land.sh`: stages one lane's files on the branch; the caller commits. It refuses foreign edits.
    - `lane-tree.sh`: a detached worktree of HEAD for one lane, sharing the venv.
    - `save-state.sh`, `hourly.sh`: save the controller scripts, `wip/` and `lanes.txt` into the repo; `hourly.sh` adds every changed tracked file and commits.
    - `stack.sh`, `w1land.sh`: build a worktree from the branch plus held patches in landing order (the landing rehearsal).
    - `clinical.sh`: runs `tests/clinical` in shards. `shardplug.py`: pytest plugin; `SHARD=i/n`.
    - `peek.py`: the last events of a running agent transcript. `audit-held.py`: compares held patches with lane commits.
    - `fix-lane.js`, `task-lane3.js`, `task-lane-w2b.js`, `task-lane-w3.js`: task workflows (implement, review, skeptic panel, fix rounds). No git writes.

## 3. What is running now

The live list, worktrees and run ids are in `docs/mvp/exec-state/tools/cloud/controller/lanes.txt` and in `wip/README.md`. At 15:15 UTC the controller reports:
- **W4 lane:** WS-12.F4 (fast load of the word list; `w03m8hbcj`, `wf_75d56fd3-b25`, worktree `ws12f4`). WS-07.11 (second factor for staff) is held.
- **WS-03.14** (signing keys, W4; `wc5bjdvl0`, `wf_a7b8e692-c5d`): held.
- **WS-15.17** (techniques follow diagnosis and risk, W5; `wsi0v79t8`, `wf_cb52549e-c8a`): held.
- **Running:** WS-13.16 with WS-14.21; WS-07.10 with WS-08.19; WS-12.15; WS-16.15 with WS-16.18; WS-03.13 (`wg4phq17l`, `wf_8aa0feee-677`, `ws0313`).
- **Next free places:** WS-03.10; WS-04.12 to WS-04.14; WS-15.19 with WS-15.21; WS-17.15; WS-18.16; then WS-05.17 and WS-05.18. The order is in `docs/mvp/exec-state/plan/W4-W5-order.md`.

## 4. Held patches and landed history

- **Held for W4 and W5 (`pending/`):** listed in section 1. In landing order they apply on the landed branch; `w4b` holds all of them already.
- **Landed history:** the patches of tasks now on the branch stay in `pending/` as history. Do not apply them again. Only their status in the tracker counts.
- **Patch that is not in `pending/`:** the W1 word-list round 3 patch `d/lex-r3.patch` was applied in the W1 candidate `w1cand`; it is now part of the landed W1.

## 5. Next steps

1. Push the 15:28 UTC landing commit (controller). The next hourly commit follows the same rule.
2. Finish the W4 and W5 lanes in section 3 and the next free places in order (`plan/W4-W5-order.md`). Each joins into `w4b`, then a joint run, then a landing.
3. Before the pilot: WS-08.F1 (lost second factor) must be landed; WS-07.11 is the second factor for staff.
4. Repeat the regression and the live runs on the final tree before the pilot.
5. Work that waits for the owner is in section 6; do not start it.

## 6. Waiting for the owner (other work continues)

- **WS-12.13:** deletes about 20 unused files. Needs the owner's yes.
- **X-05:** at least two named on-call clinicians and a fallback mailbox. Blocks go-live.
- **AWS details and the clinician names:** at the end of W5. [owner, 13:41 UTC]
- **X-06** (legal review) and **X-07** (public age recipients for SOPS, by the end of W3; now due).
- **Merge to `main`, pull requests, deploys, deletes, real patient data, spending or accounts, naming people, legal sign-off.** These stay with the owner.
- **X-15 and X-04:** clinician sign-off after a controlled launch (owner, 10:45 UTC on 2026-12-23). Not a blocker.

## 7. Known reds and traps

- **Known reds:** none in the last regression except one worktree-only case, which is not a real red. [controller]
- The baseline case `services/safety_service/tests/test_events.py::TestSafetyEventPublishing::test_no_events_emitted_without_publisher` (B-1) is cleared by WS-12.6 (CLAUDE.md).
- **Trap:** three tests of the real chat start (`test_mvp_160_ready_and_refused_chat.py`) were called "red from load" since W1. The cause was a missing audit key in the test environment. Fixed. [controller] Check the environment before you call a red "load".
- **Trap:** a set-up of one test file without a store caused 6 diagnosis failures; corrected. [controller]
- **Trap:** the clinical record and the word list must agree; a join that leaves `tests/clinical` out can hide red. [controller]
- `ready.py` counts held (review) tasks as done for dependencies. A task that depends on a held patch must have that patch applied first.
- `schedule_dag.json` and `W1-schedule.json` miss some dependency edges. Read the task section of `briefs/*-readiness.md` before dispatch.
- After a migration slot lands, recreate every database at head (`docker compose down -v`). `handoffs.md` lists the databases made before WS-09.10.
- `AUDIT_HMAC_KEY` is needed in the set-up of tests that start an audited service.
- The entrypoint exits 1 when `NAME` and `NAME_FILE` are both set. `docker compose exec` does not see variables the entrypoint exports.
- `publish(conn=)` needs an open transaction. Do not log `EventPublishError` with a traceback (PHI).
- Keep LangSmith tracing off in every environment while PYSEC-2026-4406 is open.
- Redis down (D13): access and service tokens pass; refresh and API-key tokens are refused.
- Sessions end at the latest 30 days after sign-in, however often they are refreshed.
- The chat LLM timeout cannot be set above 10 s (WS-10.11).
- One turn per thread across processes has no owner. Until someone owns it, pin one worker in a deploy test.
- **Docker Hub refuses sign-in from this VM since about 16:50 UTC on 2026-12-24.** `build-local.sh` takes the same digest from `mirror.gcr.io`. [controller]

## 8. Working rules in force (owner)

- Work only in this session on `claude/sleepy-bell-1va8qc`. Push only to that branch. Never force-push; delete nothing.
- No pull request, no merge to `main`, no deploy, no delete, no real patient data, no spending or accounts, no naming people without the owner.
- Use many agents (Opus and Sonnet); at most four container lanes and one full stack; at most four pytest processes.
- No compromise on quality: no review round, test, real-infrastructure proof or barrier is dropped to meet the date.
- When blocked, take the recommended decision from the plan or documentation, record it as a Ruling in `ledger/progress.md`, and go on. Pause only the item that needs the owner.
- Very short, plain updates in chat.
- Docs-only tasks go to Haiku. Never open a `.env` file. No secrets in any output.

## 9. Contradictions between the sources (15:15 UTC)

- The tracker and the controller's counts differ only by basis: the controller's W1 figure is 69 of 69 without the F tasks; the tracker shows 70 of 70.
- `W3-order.md` section 7 says the ruling for pages to clinicians without consent (WS-11.20) was never ledgered. **Not confirmed.**
