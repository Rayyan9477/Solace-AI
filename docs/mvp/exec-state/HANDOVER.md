# HANDOVER: Solace-AI MVP program (read this first)

Written by the scribe agent, documentation only. State at 19:40 UTC on 2026-12-25. Facts carry their source in brackets; anything not confirmed is marked **not confirmed**.

## 1. Where things stand (11:44 UTC, 2026-12-27)

- **Branch:** `claude/sleepy-bell-1va8qc`. HEAD is `ada9683` (10:57 UTC: "W5: word list increment joined; three bug fix lanes in their r..."). Earlier pushes today: `6d46b78` (07:50), `d07983b` (08:53), `c6bd5a2` (09:55). The next save is due at 11:59 UTC. `main` is `1a720d3`; do not touch it. Merging to `main`, pull requests and deploys stay with the owner. [git log; ledger]
- **Tracker (set by the controller):** 330 of 334 done; 2 in review (WS-01.11 coverage floors; WS-05.19 AWS gate run); 1 in progress (WS-03.15 removal half); 1 to do (WS-12.13, owner). [tracker]
- **W1 to W4 are landed.** The W5 work is not landed yet. It is in the joined tree `w4fix` and is saved as a patch in `exec-state/wip/` by each save. Do not apply any patch in `pending/` again. [ledger]
- **Joined in `w4fix`, in this order:** WS-18.F2 (`cec22a2`); the coverage floors of WS-01.11; the WS-12.F5 closing increment (`e180995`; 31,899 tests of the word list groups passed); WS-13.F9 (`60fbbfe`; 3,244 merge tests passed, 0 failed); WS-03.F7 (`7004245`; merge tests still running, 3,604 passed so far, none failed). [ledger 10:34, 11:33]
- **WS-03.F7 (restore and rollback):** clean after three fix rounds; the last minor point was which timeline applies after more than one restore. **Not yet rehearsed on a host:** the restore checklist and the rollback. [ledger 11:33; controller]
- **First half of the last strict live run (tree `60fbbfe`, before WS-03.F7, WS-08.F4 and WS-15.F5):** 35 of 35 passed. Still to run on the final tree: boot, crisis, chat, faults, and the dev profile. [ledger 11:44]
- **Running:** WS-15.F5 (therapy after a crisis; second fix round); WS-08.F4 (follow-up of WS-03.F7: external logins at an account takeover, and the restore script's timelines; brief `briefs/WS-08.F4-brief.md`). [controller]
- **Left of W5:** join WS-15.F5 and WS-08.F4; the second half of the live run; coverage once more against the floors; the loss check; the landing in one commit. WS-05.19 waits for AWS (X-01, X-07). WS-12.13 and the removal half of WS-03.15 wait for the owner's word. [controller]
- **Owner:** no merge to `main` now; clinical sign-off later. ETA told to the owner: W5 late evening Pakistan time on 27 December, depending on the live run. [owner, via controller]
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

## 5. Next steps (W5 landing)

1. Finish WS-15.F5 (second fix round) and WS-08.F4; join both into `w4fix`.
2. Second half of the last strict live run on the final tree (boot, crisis, chat, faults, dev profile).
3. Coverage once more against the floors of WS-01.11; the loss check against the branch.
4. Rehearse the restore checklist and the rollback of WS-03.F7 on a host (not yet done).
5. The landing of W5 in one commit (the controller's). WS-05.19 waits for AWS (X-01, X-07). WS-12.13 and the removal half of WS-03.15 wait for the owner.
6. Before staging: the `AUDIT_HMAC_KEY` rotation procedure in `docs/runbooks/secrets.md`. The owner names the two custodians (X-07) for the key escrow drill.
7. Before launch: seal `skills_practiced` (`ledger/handoffs.md`); the launch checklist is `docs/release/PRR.md`.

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
