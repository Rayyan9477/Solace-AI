# HANDOVER: Solace-AI MVP program (read this first)

Written by the scribe agent, documentation only. State at 19:40 UTC on 2026-12-25. Facts carry their source in brackets; anything not confirmed is marked **not confirmed**.

> **PAUSED again on the owner's word (2026-12-28, 19:30 UTC; it ran from 18:17). This block is newer than the sections below.** The branch holds the landed W0 to W5 (`05d9c47`); the
> fixes of the final round are not landed, they are saved as patches.
>
> - **Joined, not landed:** worktree `w4fix` (`wip/full/w4fix.patch`): WS-13.F10, WS-03.F8, WS-03.F9, WS-08.F6, WS-05.F5, WS-14.F7; the merge tests of all six are done and green.
>   `test_promtool_rule_unit_tests_pass` needs about 200 s on this machine when it is busy, its limit is 180 s: raise the limit (same time with the landed rules).
>   After a restart of the machine: start `dockerd`, then `echo 262144 > /sys/fs/cgroup/cpu/docker/cpu.shares` (only after the first container ran).
> - **Stopped in the middle, edits saved** (`wip/README.md`, `wip/full/`): WS-12.F6 (fix round 1), WS-13.F11 (review after fix round 1), WS-11.F6 (fix round 2),
>   WS-17.F3 (review after fix round 1), WS-06.F10 and WS-04.F6 (implementation). In the same session: `Workflow` with `resumeFromRunId` (run ids in `wip/README.md`). In a new one: apply the patch in a worktree on its base and
>   start the lane again with `task-lane-w3.js`; tell the implementer that its edits are there.
> - **Not started, in this order:** WS-09.F7 (LLM on Bedrock, after WS-11.F6), WS-03.F10 (the three AWS parts as one), WS-15.F7, WS-01.F6 (image scan), WS-12.F7 (documents),
>   WS-09.F6 (tests), WS-03.F11 (full disk), WS-11.F7 (session events), WS-13.F12 (page for clinicians, after WS-13.F11). Points and rulings of each lane:
>   `reviews/final-round/lanes.json`; `mkfinal.py` there makes the briefs from `hunt-confirmed.json` and `audit-confirmed.json`.
> - **Then:** join, full test round, live run in strict and dev (all of `tests/e2e`: registration now needs an admission in strict), landing in one commit, a rehearsal of the release gate.
> - 16 cases of `tests/scripts/test_aws_setup.py` are red in `w4fix` on purpose until WS-03.F10.

## 1. Where things stand (20:35 UTC, 2026-12-27)

- **Owner's words (18:59 UTC):** no pull request for now; prove that W1 to W5 are complete; hunt for critical bugs; prepare the scripts for AWS. No AWS run and no clinical sign-off for now. [ledger 18:59]
- **Branch:** `claude/sleepy-bell-1va8qc`; HEAD is `46701e5` ("Final round after W5 under way"). W0 to W5 are on the branch. `main` is `1a720d3` and is untouched. No pull request. [git log]
- **Tracker (set by the controller):** 331 of 334 done; 1 in review; 1 in progress; 1 to do. [tracker]
- **Completeness audit:** 398 tasks checked; 360 with proof; 31 with a gap; 4 superseded; 3 for the owner. 97 real gaps, 8 important. Of 768 unticked hand-offs, about 50 were open. [`reviews/final-round/completeness-audit.json`]
- **Bug hunt:** 14 important and 21 minor findings so far. The area "tests" and a second round are still running (`wf_854c8fab-e99`). [`reviews/final-round/bug-hunt.json`]
- **Running:** WS-03.F8 and WS-03.F9 (AWS); WS-12.F6; WS-13.F10; WS-14.F7; WS-11.F6.
- **Waiting, in this order:** WS-13.F11; WS-08.F6; WS-06.F10; WS-04.F6; WS-17.F3; WS-15.F7; WS-01.F6 (image scan); WS-05.F5 (AWS host side, after WS-03.F8); WS-12.F7 (documents); WS-11.F7 (session events); WS-09.F6 (missing tests); WS-13.F12 (page for clinicians, after WS-13.F10 and WS-13.F11). Briefs are in `exec-state/briefs/`; those not yet written are made from the findings.
- **First real image scan:** 182 findings, 84 with a fix (`reviews/final-round/scan/`). [controller]
- **Resume:** `exec-state/wip/README.md` names each running lane, its base and its patch. [controller]
- **After the lanes:** join; full test round; live run; a rehearsal of the release gate on local Docker; landing. No pull request. [controller]
- **Commit rule:** at most one commit an hour unless urgent. [owner rule]

## 2. How to resume in a new session

1. Read this file, the top entries of `docs/mvp/LOG.md`, `docs/mvp/TRACKER.md`, `docs/mvp/exec-state/tools/cloud/controller/lanes.txt` (the live lane list), and the last 250 lines of `exec-state/ledger/progress.md` (long lines; cut them).
2. `git status`, `git log --oneline -5`, then `ps` and `docker ps`. If Docker is down: `service docker start` normally; after a container restart the init script cannot raise the file limit, so start the daemon directly: `nohup setsid /usr/bin/dockerd -p /var/run/docker.pid`. Then `echo 262144 > /sys/fs/cgroup/cpu/docker/cpu.shares`.
3. If `.venv/bin/python` is missing: `bash scripts/cloud/setup.sh` (3 to 5 minutes). [CLAUDE.md]
4. Tests (CLAUDE.md): `export PYTHONPATH="$PWD:$PWD/src" ENVIRONMENT=test TELEMETRY_ENABLED=false`, then `.venv/bin/python -m pytest <path> -o "addopts=" -p no:logging -q`. At most four pytest processes at a time. Real infrastructure needs `SOLACE_REQUIRE_REALINFRA=1` and Docker on. Remove images by tag only.
5. Sync the shared venv only when no pytest runs: `uv pip sync --python .venv/bin/python --require-hashes requirements-dev.lock`. [ledger, WS-01.F5]
6. **Rebuild a worktree from its base:** `git worktree add --detach <dir> <base>`, then `ln -s /home/user/Solace-AI/.venv <dir>/.venv`. `controller/lane-tree.sh` does both.
7. **Apply a saved patch:** in that worktree, `git apply --3way --index <patch>`. Check that the patch's base is on HEAD (`git merge-base --is-ancestor <base> HEAD`). `wip/full/` holds self-contained patches of every running lane; use it first.
8. **A lane result with lenses 0 or impl null is not a review.** [controller]
9. **Chains:** the next task of a chain starts on the reviewed tree of the one before, in its own worktree. Do not rebase onto a tree that has not been reviewed.
10. Controller scripts in `docs/mvp/exec-state/tools/cloud/controller/`: `ready.py` (counts and ready tasks), `lane.py` and `record.py` (finished lanes and their ledger entries), `hold.sh` (holds a task and saves its patch), `check-hold.sh` and `light-hold.sh` (hold checks), `land.sh` (stages a lane's files; the caller commits), `lane-tree.sh` (worktree of HEAD), `save-state.sh` and `hourly.sh` (save and commit), `stack.sh` and `w1land.sh` (landing rehearsal), `clinical.sh` and `shardplug.py` (test shards), `peek.py` and `audit-held.py` (lane checks). The `*.js` files are task workflows; they make no git writes.

## 3. What is running now

The live list is `docs/mvp/exec-state/tools/cloud/controller/lanes.txt`. Lanes still running from before may finish; no new W4 or W5 lane starts until the testing round is done. At 23:20 UTC the controller reports:
- **Follow-up lanes (on `w3fu`):** WS-06.F3, WS-15.F2, WS-13.F4, WS-12.F5, WS-12.F4 (with them), WS-13.F6 (in review).
- **Bug round:** `wf_23990543-f52` (read only).
- **Still running from before:** WS-04.13, WS-03.12, WS-03.11, WS-03.17, WS-13.17, WS-16.20.

## 4. Held patches and landed history

- **Held for W4 and W5 (`pending/`):** WS-07.10 with WS-08.19, WS-03.13, WS-04.12, WS-16.15 with WS-16.18, WS-07.9, and the earlier W4 and W5 holds. Each applies on `w4b` in its own worktree.
- **Controller join patches** (`W4-JOIN-*.patch`): see section 1. They land with W4.
- **Landed history:** the patches of tasks now on the branch stay in `pending/` as history. Do not apply them again.

## 5. Next steps

1. Finish the running lanes (see section 1); each lane's base and patch are in `exec-state/wip/README.md`.
2. Work the waiting lanes in the order listed in section 1, and write any missing brief from its findings.
3. Join all lanes; the full test round; a live run; a rehearsal of the release gate on local Docker.
4. Land on the session branch in one commit (the controller's). No pull request.
5. Owner only: WS-05.19 (AWS gate; X-01, X-07); WS-12.13 and the removal half of WS-03.15; X-05; X-06; the SMS provider under a BAA; the pilot user list. After the launch: X-15 and X-04.

## 6. Waiting for the owner (other work continues)

- **WS-12.13:** deletes about 20 unused files. Needs the owner's yes.
- **X-05:** at least two named on-call clinicians and a fallback mailbox. Blocks go-live.
- **AWS details and clinician names:** at the end of W5. [owner, 13:41 UTC on 2026-12-24]
- **X-06** (legal review) and **X-07** (public age recipients for SOPS; now due).
- **Merge to `main`, pull requests, deploys, deletes, real patient data, spending or accounts, naming people, legal sign-off.** These stay with the owner.
- **X-15 and X-04:** clinician sign-off after a controlled launch. Not a blocker.

## 7. Known reds and traps

- **Known reds:** none in the last regression except one worktree-only case, which is not a real red. [controller]
- **Trap:** the W4 strict failures were faults of the tests, not of the code (proved per case). Check the test set-up before you call a red a code fault.
- **Trap:** three tests of the real chat start (`test_mvp_160_ready_and_refused_chat.py`) were called "red from load" since W1; the cause was a missing audit key in the test environment. Fixed. [controller]
- **Withdrawn hand-off:** WS-17.F2 was wrong and is withdrawn. The memory cache has been encrypted since WS-17.F1. Do not bring the old trap back. [controller]
- `ready.py` counts held (review) tasks as done for dependencies. A task that depends on a held patch must have that patch applied first.
- After a migration slot lands, recreate every database at head (`docker compose down -v`).
- `AUDIT_HMAC_KEY` is needed in the set-up of tests that start an audited service.
- The entrypoint exits 1 when `NAME` and `NAME_FILE` are both set. `docker compose exec` does not see variables the entrypoint exports.
- `publish(conn=)` needs an open transaction. Do not log `EventPublishError` with a traceback (PHI).
- Keep LangSmith tracing off in every environment while PYSEC-2026-4406 is open.
- Docker Hub refuses sign-in from this VM since about 16:50 UTC on 2026-12-24. `build-local.sh` takes the same digest from `mirror.gcr.io`. [controller]
- The memory service keeps a user's last 20 messages in clear for up to 4 hours (tier 2). Fix before real data.

## 8. Working rules in force (owner)

- Work only in this session on `claude/sleepy-bell-1va8qc`. Push only to that branch. Never force-push; delete nothing.
- No pull request, no merge to `main`, no deploy, no delete, no real patient data, no spending or accounts, no naming people without the owner.
- Use many agents (Opus and Sonnet); at most four container lanes and one full stack; at most four pytest processes.
- No compromise on quality: no review round, test, real-infrastructure proof or barrier is dropped to meet the date.
- When blocked, take the recommended decision from the plan or documentation, record it as a Ruling in `ledger/progress.md`, and go on. Pause only the item that needs the owner.
- Very short, plain updates in chat. Never open a `.env` file. No secrets in any output.

## 9. Contradictions between the sources

- `TRACKER.md` may show a lane as in progress for a short time after it is landed; the controller updates the row at landing.
- `W3-order.md` section 7 says the ruling for pages to clinicians without consent (WS-11.20) was never ledgered. **Not confirmed.**
