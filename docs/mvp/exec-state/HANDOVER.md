# HANDOVER: Solace-AI MVP program (read this first)

Written by the scribe agent, documentation only. State at 19:40 UTC on 2026-12-25. Facts carry their source in brackets; anything not confirmed is marked **not confirmed**.

## 1. Where things stand (19:40 UTC, 2026-12-25)

- **Branch:** `claude/sleepy-bell-1va8qc`. Last save `45f1e23` (19:32 UTC); next save 20:33 UTC. `main` is `1a720d3`; do not touch it without the owner. Merging to `main` and pull requests stay with the owner. [git log; controller]
- **Container restart:** at 17:31 UTC. Nothing was lost. After a restart run `service docker start`, then `echo 262144 > /sys/fs/cgroup/cpu/docker/cpu.shares`. [controller]
- **Counts (tracker, 19:33 UTC):** done 276 of 334 (W0 65, W1 70, W2 77, W3 64); held (review) 25; in progress 6; not started 27. Pending patches: 184 files in `exec-state/pending/`. [tracker; ls pending]
- **W0 to W3 are done and on the branch** (landing `8e17f4d`, 15:28 UTC). **One W3 point is still open: the audit rows.** The W3 exit criterion "every PHI access has a row" was not met at the barrier: a sweep of 148 routes found 13 routes or cases without an audit row (6 important; notification, user, safety, orchestrator). A 14th gap, `POST /users/account-setup`, was found later and closed. [controller; `reviews/phi-audit-sweep-2026-12-25.json`]
- **Audit fix (worktree `w3aud`):** WS-13.F5 and WS-11.F4 are built, reviewed and merged onto the landed code. WS-13.F5 is without its W4 parts, applied by hand and reviewed independently. Strict live run of `w3aud` so far: boot and secrets 56 passed, chat 28 passed, crisis 6 passed; faults still running. [controller]
- **Left for W3:** the last round of WS-11.F4 (`wf_94cbfdc4-1ed`: an audit row for every shown crisis object, bounded against a flood); its merge into `w3aud`; the chat part live again; then the landing on the branch. [controller]
- **W4 (worktree `w4b`):** WS-07.9 held (ruling 18:47: four grants of the service matrix removed); WS-07.10 with WS-08.19, WS-03.13, WS-04.12, WS-16.15 with WS-16.18 held and joined into `w4b`. WS-12.15 is in its hold check. [controller; ledger]
- **W4 join patches** (in `pending/`, test or config only; they land with W4): `W4-JOIN-codec-list`, `W4-JOIN-pace-test`, `W4-JOIN-runbook-keys`, `W4-JOIN-e2e-readers`, `W4-JOIN-seed-text`, `W4-JOIN-password-rows`, `W4-JOIN-unused-grants`. [ls pending]
- **First strict live run of `w4b`:** crisis 6 passed, faults 14 passed, chat 19 of 21, boot 55 of 60. All 7 failures were faults of the tests (cause proved for each) and are corrected. Boot and chat must run again. [controller]
- **Owner:** weekly usage is no longer a limit; keep other tasks going when something needs the owner. Dates: W1 on 25 December (evening, Pakistan time), W2 on 26, W3 on 27. Clinician names and AWS details come at the end of W5. Full speed without compromise on quality; use a swarm of Opus and Sonnet agents. [owner, via controller]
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

The live list is `docs/mvp/exec-state/tools/cloud/controller/lanes.txt` (saved at each commit). At 19:40 UTC the controller reports:
- **W3 audit:** WS-11.F4 last round (`wf_94cbfdc4-1ed`), then the merge into `w3aud`, the chat part live again, the landing.
- **W4:** WS-12.F4 (fast load of the word list); WS-03.10; WS-04.13; WS-15.19 with WS-15.21; WS-18.16. WS-12.15 is in its hold check.
- **Next:** WS-04.14 (after WS-04.13); WS-05.17; WS-17.15; WS-16.19 with WS-16.20; WS-03.12; WS-06.13.

## 4. Held patches and landed history

- **Held for W4 and W5 (`pending/`):** WS-07.10 with WS-08.19, WS-03.13, WS-04.12, WS-16.15 with WS-16.18, WS-07.9, and the earlier W4 and W5 holds. Each applies on `w4b` in its own worktree.
- **Controller join patches** (`W4-JOIN-*.patch`): see section 1. They land with W4.
- **Landed history:** the patches of tasks now on the branch stay in `pending/` as history. Do not apply them again.

## 5. Next steps

1. The W3 audit landing: WS-11.F4 last round, merge into `w3aud`, chat part live, then the landing on the branch.
2. The hourly saves (next 20:33 UTC).
3. W4 landing: the held W4 lanes and the `W4-JOIN-*` patches join into `w4b`; then the strict live runs (boot and chat run again on `w4b`).
4. **Before staging:** the rotation procedure of `AUDIT_HMAC_KEY` in `docs/runbooks/secrets.md` (hand-off, after WS-03.10).
5. Before the pilot: WS-08.F1 (lost second factor) must be landed; WS-07.11 is the second factor for staff.
6. W5 after W4, then AWS and the staging smoke run, per owner.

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
