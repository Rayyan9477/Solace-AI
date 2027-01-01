# HANDOVER: Solace-AI MVP program (read this first)

Written by the scribe agent, documentation only. State at 19:40 UTC on 2026-12-25. Facts carry their source in brackets; anything not confirmed is marked **not confirmed**.

> **Final round LANDED, and WS-12.13 and WS-13.F13 done (2027-01-01, 06:21 UTC). This block is newer than everything below.** The branch has all of W0 to W5, with the final increment (about 02:45 UTC, 2026-12-31) and, with the commit of 07:21 UTC, WS-12.13 and WS-13.F13. No lane is unfinished. Do not apply any landed patch again.
>
> - **WS-12.13 (unused code, settings and packages deleted on the owner's word of 2026-12-31, "Delete them now"), with the removal half of WS-03.15: done.** Tests collected 63,725 before and 63,501 after (276 ids out, 52 in; each one explained in `reports/WS-12.13-report.md`). Unit suites 55,011 passed; coverage 89.4 and every floor (safety-service floor raised from 78 to 80). Every container group passed; the only red in both runs is `test_mvp_008 [.venv/x]`, the link of a worktree. Live strict: crisis 31, journeys 114, phrase recall 1, restart, logs and autoheal 4, all passed. Live dev: crisis 31, journeys 82, phrase recall 1, restart, logs and autoheal 3; the power cut failed there on its first run ever and now runs in strict only (ruling in the ledger). Not run: `tests/clinical/test_screen_text_properties.py` (over an hour); no line in `src/solace_clinical` has changed since its last green run.
> - **WS-13.F13 (alert page keeps its answer): done** (`reports/WS-13.F13-report.md`). A clinician's "Yes, resolve" answer was wiped at once when the page still had a list to fetch; the answer now stays for one list. RED 1 failed, GREEN 59 passed; notification suite 1890 passed.
> - **Rulings:** the power cut of `tests/e2e/test_w3_restart.py` runs in strict only (in dev a service that starts before Postgres stays up without it, by design). No rollback to a release from before WS-12.13 (`docs/runbooks/deploy.md`); no such release ever ran on a strict host. The three deleted key names in `solace-restore.sh` and `key_escrow.py` are confirmed by the closing review (20 harness cases).
> - **Release:** the new user-service image goes together with the new compose files and the secrets file without the three Fernet names.
> - **Release-gate rehearsal (finished, not passed):** two runs on `a9cbaa4` under production settings, 13 hours; 63,882 tests in each run; 63 excused skips; the same one failure in both runs: `test_the_results_in_the_release_folder_are_no_file_of_the_release`. The fault was in that test (its sample file was named `code.py`, so Python wrote a `__pycache__` into the sample folder and the test counted it), not in the gate or the product. Fixed in `fff8a3e`; 220 tests of that file pass in a fresh archive of the newer commit. The tool said "REHEARSAL NOT ok" for that reason. No rehearsal has said "ok"; neither the gate nor the rehearsal is recorded as passed. `TIMEOUT_HOURS` stays 24 (13 hours measured on 4 cores).
> - **Live crisis parts (earlier, on the joined tree):** strict 31 of 31, dev 31 of 31; phrase recall strict and dev passed.
> - **Cleanup done:** images removed by tag, one test container and anonymous volumes, the release folder. Follow-up (minor, no data): every live stack leaves four empty anonymous volumes behind although it goes down with `-v`.
> - **Left for the owner:** pull request ("Not yet", 2026-12-31); WS-05.19 on AWS ("Later"; X-01, X-07); X-05 on-call clinicians ("Still looking"; needed before launch); X-06. After the launch: X-15 and X-04.
> - **Follow-ups recorded, not part of the program:** digits in a hyphenated age; a child online who writes the age with an article; an age with a half; two ages that share a unit; an age after the word for the person.
> - **Before staging and launch:** the `AUDIT_HMAC_KEY` rotation procedure in `docs/runbooks/secrets.md`; seal `skills_practiced` (`ledger/handoffs.md`); release notification-service together with `docker-compose.prod.yml` and the Caddyfile (strict needs `CORS_ALLOWED_ORIGINS`). Release therapy-service before or with the orchestrator, memory-service with the orchestrator, analytics with user-service.
> - After a restart of the machine: start `dockerd` (after a container restart: `nohup setsid /usr/bin/dockerd -p /var/run/docker.pid`), run one container, then `echo 262144 > /sys/fs/cgroup/cpu/docker/cpu.shares`.
> - **Owner only:** WS-05.19 (AWS; X-01, X-07); X-05; X-06; X-15 and X-04 after the launch. No pull request, no AWS run, no clinical sign-off for now.

> **(older) Final round RUNNING (2026-12-29, 19:15 UTC). This block is newer than the sections below.** The branch holds the landed W0 to W5 (`05d9c47`). The fixes of the final round are NOT landed; they are saved as patches. Do not apply the patches in `pending/` or `wip/` that have landed.
>
> - **Joined and tested, not landed** (worktree `w4fix`, HEAD `d6ba703`, `wip/full/w4fix.patch`), 16 of 22 fix lanes: WS-13.F10, WS-03.F8, WS-03.F9, WS-08.F6, WS-05.F5, WS-14.F7, WS-17.F3, WS-11.F6, WS-09.F7 (LLM on Bedrock), WS-06.F10 (events: 7 days, last flush, dead-letter command), WS-09.F6 (missing tests), WS-15.F7 (`82ed5b0`), WS-13.F11 (`c83431c`), WS-01.F6 (image security, `3d1084e`, `1ddd075`), WS-11.F7 (session events, `5f6994e`), WS-12.F6 (word list 1.2, `5e42f67`; its merge tests are running). Merge tests of all but WS-12.F6 green. The controller's time limit cut one test run (tests/deploy): rerun it in full.
> - **Early live run of the joined tree `5f6994e`:** strict 147 passed, 1 failed (an outdated list in a test, corrected in `3090baf`, still to be shown live); dev 60 passed.
> - **Running** (6; stopped by the weekly usage limit from about 01:00 to 02:00 UTC on 2026-12-29, then the machine restarted; resumed 10:27 UTC; nothing lost; run ids in `wip/README.md`): WS-04.F6 (`ws04f6`, `wf_65ce0da8-2c1`); WS-13.F12 (`ws13f12`, `wf_a5d82b1e-959`); WS-03.F10 (`ws03f10`, `wf_5f488858-ab0`) and WS-03.F11 (`ws03f11`, `wf_183a5e13-55e`), both on the provisional base `937772f`; WS-12.F7 (`ws12f7`, `wf_c27976b9-ed4`) on a provisional join; WS-12.F8 (`ws12f8`, `wf_fd27dda8-662`, ages in other spellings in the crisis word list; brief `briefs/WS-12.F8-brief.md`) on `d6ba703`.
> - **Waiting:** none.
> - **Controller notes:** `test_ws06_f9_consumer_restarts` no longer depends on luck. user-service masks a one-letter address in its log. Finished worktrees were archived as local refs `refs/archive/<name>` and removed (252); the pushed patches are unchanged.
> - **At the join (controller):** WS-04.F6: add the alert KafkaRetentionNotShortened (text in the report of WS-06.F10, section Hand-off). WS-04.F6: resolve the four text conflicts with `scratchpad/d/res04.py` (keep the CI check of WS-09.F6 in cd.yml, one Python base in fake-llm, `safety_assessment_publish_failed` in the search of the checklist). WS-03.F11: its hand-off for DEPLOY.md lands together with it, else `test_mvp_043` is red. Landing: `tools/cloud/images` of `w4fix` go along (`w4land.sh` does it). WS-15.F7: `response_generator.with_resources` adds the list unless the reply names ALL contacts (now any). [Done: the two points of WS-15.F7 (with_resources) and WS-13.F11 (`handoffs.md:1360`) are closed; WS-12.F6 points are done.] The images `solace/user-service:dev`, `solace/pg-backup:dev` and `solace/migrate:dev` hold unmerged code: all images are built again for the live round.
> - **At the last joins (controller, 2026-12-29 20:00 UTC):** WS-12.F7 (documents, clean, tree `ca4f04e`): its files under `docs/mvp` (OPEN-ITEMS, README, TRACKER, `tools/mvp_docs.py`) go into the main checkout by hand, then `mvp_docs.py build`; tick the lines of
>   `handoffs.md` that its report names (Hand-offs 6); LOG line for X-16, X-17, R-16; CLAUDE.md: 337 tasks. WS-12.F8: the texts of WS-12.F7's hand-off 1 (11.7, 11.10 item 4, YAML comments), then `RENEW_LINT_DIGEST`. WS-13.F12: hand-off 2 (KNOWN-LIMITATIONS 2.7, crisis-escalation.md).
>   WS-03.F10: hand-off 3 (`deploy.md`), the DEPLOY.md text of WS-03.F11, the guard rules take `tcp` only (AUD-WS-03-3), and at the very end the 16 markers "[proposed, not in the ledger yet]" in PRR.md become `progress.md 2026-12-27T19:43:45` (AUD-WS-05-3).
> - **Then:** run `tests/clinical/test_screen_text_properties.py` once on a quiet machine; loss check against `05d9c47`, full test round, live run in strict and dev (all of `tests/e2e`: registration needs an admission in strict; rebuild fake-llm; the live round includes `tests/e2e/test_ws13_f11_browser_access.py`; notification-service needs `CORS_ALLOWED_ORIGINS` in strict and goes out together with `docker-compose.prod.yml` and the Caddyfile), landing in one commit,
>   a rehearsal of the release gate (commands in `reports/WS-05.F5-report.md`).
> - After a restart of the machine: start `dockerd`, run one container, then `echo 262144 > /sys/fs/cgroup/cpu/docker/cpu.shares`.
> - 16 cases of `tests/scripts/test_aws_setup.py` are red in `w4fix` on purpose until WS-03.F10.
> - **Owner only, unchanged:** WS-05.19 (AWS; X-01, X-07); X-05; X-06; X-15 and X-04 after the launch. No pull request, no AWS run, no clinical sign-off for now.

## 1. Where things stand (12:36 UTC, 2026-12-29)

- **The block at the top of this file is the newest state. Read it first.** HEAD is `042933a` ("Final round: ten fix lanes joined and tested, six un..."). `main` is `1a720d3`; do not touch it. [git log; controller]
- **Final round:** 11 of 21 fix lanes are joined in `w4fix` with green merge tests, not landed. Six lanes are running; four are not started. [controller]
- **Weekly usage limit:** the six lanes stopped from about 01:00 to 02:00 UTC on 2026-12-29; the machine restarted; they resumed at 10:27 UTC; nothing was lost. [ledger 10:26]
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

Running (resume with `resumeFromRunId`; run ids in `exec-state/wip/README.md`): WS-12.F6 (fix round 1); WS-13.F11 (fix round 3); WS-04.F6 (fix round 1); WS-15.F7 (fix round 1); WS-11.F7 and WS-01.F6 (implementation). Joined, not landed: the eleven in `w4fix` (`wip/full/w4fix.patch`), listed in the block at the top.

## 4. Held patches and landed history

- **Held for W4 and W5 (`pending/`):** WS-07.10 with WS-08.19, WS-03.13, WS-04.12, WS-16.15 with WS-16.18, WS-07.9, and the earlier W4 and W5 holds. Each applies on `w4b` in its own worktree.
- **Controller join patches** (`W4-JOIN-*.patch`): see section 1. They land with W4.
- **Landed history:** the patches of tasks now on the branch stay in `pending/` as history. Do not apply them again.

## 5. Next steps (in line with the block at the top)

1. Finish the running lanes (WS-12.F6, WS-13.F11, WS-04.F6, WS-15.F7, WS-11.F7, WS-01.F6); then the not-started ones: WS-03.F10, WS-13.F12, WS-03.F11 (after WS-04.F6) and WS-12.F7 (last).
2. Rerun the `tests/deploy` group in full on `w4fix` (the controller's time limit cut one run).
3. The join of the remaining lanes; the full test round; a live run; a release-gate rehearsal on local Docker; the landing on the session branch (the controller's). No pull request.
4. Owner only: WS-05.19 (AWS; X-01, X-07); X-05; X-06. After the launch: X-15 and X-04.

## 6. Waiting for the owner (other work continues)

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
