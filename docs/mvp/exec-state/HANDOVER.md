# HANDOVER: Solace-AI MVP program (read this first)

Written by the scribe agent, documentation only. State at 19:40 UTC on 2026-12-25. Facts carry their source in brackets; anything not confirmed is marked **not confirmed**.

## 1. Where things stand (16:04 UTC, 2026-12-26)

- **Pushed:** `223ab09` (14:06 UTC: the W1 to W3 clean-up landed) and `5a36946` (15:10 UTC; HEAD). The next commit is at about 16:12 UTC. `main` is `1a720d3`; do not touch it. [controller]
- **Clean-up of W1 to W3:** landed on the branch (`223ab09`). Testing round evidence (14:05 UTC): 747 test files, 41,388 passed; live 169 of 169 in strict and dev. [controller]
- **Owner order:** the clean-up and the testing round on W1 to W3 are done; W4 is under way; no merge to `main` now; clinical sign-off later. ETA told to the owner: W4 on 27 December, afternoon or evening Pakistan time. [owner, via controller]
- **W4 tree `w4fix` (now `1f49193`;** copy `exec-state/wip/W4-TREE-with-fixes.patch.gz`): word list 1.1 joined; WS-01.10, WS-05.18 and WS-01.13 clean and joined; `cryptography` 50.0.2; one live audit test of W3 that a join had lost is back. First live run of the whole tree: 159 of 159 (strict 122 with the audit journey and autoheal; dev 37). [controller]
- **Still open for W4:** WS-04.14 (log pipeline; fix round 1, `wf_34424172-146`); the increment of WS-12.F5 (fix round 3, `wf_b2ec8f42-c50`; one important finding: negated forms of rule `SI-NO-REASON`); the live run of `tests/e2e/test_w4_enterprise.py` (started 15:59 UTC). Then a full test round, a last live run and the landing. [controller]
- **W5 in free places, held until W4 has landed:** WS-16.19 (`wf_812714c6-ffc`), WS-18.17 (`wf_e32a5c1a-06d`), WS-06.13 (`wf_e4b90767-c68`). [controller]
- **Test environment:** the W4 tree needs its own environment (`requirements-dev.lock` of the W4 tree, `cryptography` 50.0.2). The shared `.venv` is synced to it at the W4 landing. [controller]
- **Tracker, 16:03 UTC:** done 276 of 334; held (review) 40; in progress 4; not started 14. Pending patches: 198 files in `exec-state/pending/`. [tracker; ls pending]
- **Commit rule:** at most one commit an hour unless urgent. [owner rule]

## 2. How to resume in a new session

1. Read this file, the top entries of `docs/mvp/LOG.md`, `docs/mvp/TRACKER.md`, `docs/mvp/exec-state/tools/cloud/controller/lanes.txt` (the live lane list), and the last 250 lines of `exec-state/ledger/progress.md` (long lines; cut them).
2. `git status`, `git log --oneline -5`, then `ps` and `docker ps`. If Docker is down: `service docker start`. Then `echo 262144 > /sys/fs/cgroup/cpu/docker/cpu.shares`.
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

## 5. Next steps (in the owner's order)

1. WS-15.F3 (clinical-2), then all joins into `w3bug` through `w123/qmerge.sh`.
2. The testing round: full regression; all of `tests/realinfra`; all of `tests/e2e` in strict.
3. Land on the branch.
4. Then W4: the held W4 lanes; WS-03.17 (last round); WS-01.10, WS-01.13, WS-04.14 and WS-05.18 (not started); one more strict live pass of `w4b`; the W4 landing.
5. Before staging: the `AUDIT_HMAC_KEY` rotation procedure in `docs/runbooks/secrets.md` (after WS-03.10). The owner names the two custodians (X-07) for the key escrow drill.
6. Before the pilot: WS-08.F1 (lost second factor) must be landed; WS-07.11 is the second factor for staff. Before launch: seal `skills_practiced` (`ledger/handoffs.md`).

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
