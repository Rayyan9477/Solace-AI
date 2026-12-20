# W1 next steps: one plan for the rest of W1

Written 2026-12-07 from `main` at `348a488`. Revised the same day after the opus and AGY critique (see section 12). This is a planning file only, and it stays uncommitted.
Sources: the six survey files in `D:/tmp/mvp-exec/plan-w1/` (01-state, 02-phase-a, 03-ws123, 04-phase-b-barrier,
05-workflow-rework, 06-agy-risks), plus read-only checks made for this synthesis and its revision (noted where used).
Crisis lexicon content is named by rule id and finding id only. "R-n" continues the preflight ruling series (R-1 to R-13).

## 1. Where W1 stands, and what the owner does before go

| Part | Rows | Done | Blocked | Remaining | Needs Docker |
|---|---|---|---|---|---|
| Phase A (34 rows plus WS-12.F1) | 35 | 12 | 1 (WS-12.3) | 22 | 21 of 22: 19 flagged real-infra, plus WS-03.19 and WS-05.21. Only WS-06.9 runs without Docker. |
| Phase B | 35 | 0 | 0 | 35 | 8 (13.4, 13.8, 13.10, 12.9, 14.5, 14.6, 14.8, 14.9) |
| Barrier (E1-E8, bug rounds) | 8 criteria | 0 | - | all | E2-E5 and E8 |
| **W1** | **70** | **12** | **1** | **57** | |

- WS-15.22 (W2) is already done (pulled forward in 9db8904, `progress.md:548`). It also fixed the 7 therapy reds (R-8): the tracker says "therapy 526 passed".
- WS-12.3's round-2 code is on main (ca0f8d4), but it was never re-reviewed or reported. PR #8 (9db8904) fixed the lookaheads,
  AB-HITS-ME and the LLM strictness rule. The rule is verified at `services/shared/infrastructure/llm_client.py:123-128`:
  the service environment OR the bare ENVIRONMENT.
- Rule R-2: no phase-B task starts until every phase-A task is done. Trust the workflow's R-2 check, not `pick_ready --phase B`.
  pick_ready shows 9 FREE B tasks only because the tracker leaves out the phase-A dependencies.
- D-26 is already decided (Decided (default), `DECISIONS.md:43`). The controller ticks `handoffs.md:80` in Step 0 with a Ruling that cites it.
- **Environment (measured 2026-12-07):**
  - The Docker daemon is down. Free RAM is 19 GB of 63 GB.
  - **C: has 0.4 GB free.** One check the same day saw 37 MB. C: holds Docker's 96 GB disk image, `%TEMP%`, pytest `tmp_path`, the agent transcripts and the gemini/AGY plugin cache.
  - **D: has 0.8 GB free.** D: holds the repo, `D:/tmp` and the venvs.
  - Nothing can start safely until disk is freed.

**Owner checklist before go (in this order)**

- [ ] **Free disk (D1). This is a precondition of every step.**
  - At least 5 GB on C: and 2 GB on D: before Steps 0 and 1 start.
  - At least 40 GB on C: and 10 GB on D: before Step 2.
  - Only the owner chooses what goes. After Docker starts, `docker system df` shows candidates; remove images by tag only.
    The `D:/tmp` scratch folders (venv-trim, rawbackup, skeptic, lc-review5-clone) hold about 3.3 GB.
  - The controller checks free space before each step and each sitting, and stops below the floor.
- [ ] **Branch (D2).** `git switch -c w1-crisis-path-2` from `348a488`. Step 1 and the workflow both refuse `main` and a detached HEAD.
- [ ] **Dry-run clone (D25).** Run one command for Step 0's sandbox:
  `git clone --depth 1 --branch main file:///D:/Repo/Contextual-Chatbot D:/tmp/mvp-exec/wf-dry; git -C D:/tmp/mvp-exec/wf-dry switch -c wf-dry`
- [ ] **Approve D1-D25 (section 10)**, or name the ones to change. Look at these explicitly:
  - D9: the clinical levels;
  - D10: AGY drafts phrase entries;
  - D13: token revocation fails open on a Redis error;
  - D15: W2 crisis consumers wait for X-15;
  - D24: the CLAUDE.md edit.

  Steps 0 and 1 start after the approval and the disk floor.
- [ ] **Docker ON for Steps 2-4.** Start Docker Desktop; the service is set to manual today.
- [ ] **X-15: name the clinician (D12)** before barrier step 10. It is not needed to build.
- [ ] **E7 statement (D14), at barrier step 10:** in your own words, accept the provisional D-05, D-06, D-22, D-28 and D-29 values as built.
- [ ] **After each run:**
  1. Run that run's commit script (2.2), and read its WARNING blocks first.
  2. Push the branch.
  3. Report the branch's CI result. The barrier gate needs it (E1).
- **Not needed for W1:** X-04, X-05 and X-14 (go-live and cloud CI only). The E2E runs use synthetic clinicians and the local Docker host.

## 2. Step 0: the no-git workflow rework (about 5-6 h; runs alongside Step 1; disk floor first)

### 2.1 Change list

| Area | Change |
|---|---|
| COMMON prompt | No agent makes a git write or runs `gh`. Read-only git and `mvp_exec.py checkpoint` are allowed. `restore_from_tree.py` is allowed for the controller only. Other lanes' uncommitted work is in the same tree: never revert files outside your declared paths. Cite crisis content by rule id and finding id only. |
| Preflight | Read-only. Records the branch, HEAD, `now`, the baseline dirty list and the free disk. Refuses `main`, a detached HEAD, and disk below the floor (2 GB on D: and 5 GB on C:; 10 GB and 40 GB from Step 2 on). It does no fetch, switch or pull. `require_clean` is optional, default false. |
| Done-set refresh (new) | The bookkeeper returns the tracker's done ids after each task. The lane merges them, plus the ids in `D:/tmp/mvp-exec/wf/external-done.json`, into `done`. When nothing is ready and only external dependencies block, a Haiku poll agent re-reads both every 20-30 min until `drain_at`. |
| Bookkeeper (Haiku) | Edits only the tracker and the ledger, under the state lock. Appends one block per task to `D:/tmp/mvp-exec/wf/<run_id>-commit-commands.ps1` through `docs/mvp/exec-state/tools/append_commit_cmds.py`: the agent passes JSON, and the tool writes the PowerShell. Returns `files_listed`, `shared`, `unowned_dirty` and `done_ids`. |
| append_commit_cmds.py (new tool, TDD, Opus) | Lists the paths that differ from HEAD plus untracked files (`git ls-files --others --exclude-standard`). The first task to touch a file owns it; later tasks get `# shared with <id>`. If a task edited a baseline-dirty path, the script gets a loud WARNING block that the owner reads before running it. Refuses `.env*`, `*.pem`, `*.key` and `*secret*`. Emits parseable PowerShell and calls only read-only git verbs. The RED test covers each of these. |
| Script guards (Opus) | Assert-Files, Assert-OnlyStaged, and `git commit -- <files>` per task. The HEAD guard checks that the recorded HEAD is an ancestor of the current HEAD on the same branch. The phase close stamps each code file's blob hash; the script stops on any file whose hash has changed since (another run touched it) and names the file. A file with no diff left is skipped. Blocked tasks are left out unless `-CommitBlocked` is given (default **false**). One script per run. |
| State lock (new, TDD, Opus) | `mvp_docs.py` and `mvp_exec.py` take `D:/tmp/mvp-exec/state.lock` around every write to TRACKER, README, progress, handoffs and snapshots.log. RED test: two concurrent `set` calls lose no row. The new files go in with one write each while Step 1 is between slices. |
| Restore helper (new, TDD, Opus) | `docs/mvp/exec-state/tools/restore_from_tree.py <tree> <path>...` writes the bytes of `git show <tree>:<path>` over each file. It replaces `D:/tmp/mvp-exec/tools/rollback.ps1`, which runs `git restore`. Controller only. |
| Phase close (Sonnet) | Runs the sitting's AGY gate first (R-26). Then writes the report, LOG, README, the final state block, and a PR body file under `D:/tmp/mvp-exec/wf/`. It writes the script only after AGY's confirmed safety or security findings are fixed or closed. Parse-checks the script. Returns `owner_commands`. No push and no `gh`. |
| Lane code | A `call()` wrapper. On a null agent (content filter or crash), retry narrowed to ids only, one open finding at a time, until every open finding has been attempted. A fix round is charged only after that. A second null on the same finding marks the task blocked with a Ruling, after the other findings have been attempted. Keeps a run tally of agents by role, nulls, retries and wall time. |
| Run-file features | `drain_at` and `no_docker` move into the repo copy. Regenerate the run file with `build_w1_schedule.py --emit-run` (output under `D:/tmp/mvp-exec/wf`). |
| Scheduler | Applies R-15 and R-20. Adds a `priority` field for R-24 and R-23. Adds a phase `F` with keys, models and real-infra flags, so the barrier prep tasks and bug-round tasks run through the same loop. |
| Schedule | `build_w1_schedule.py` gets the R-15 to R-21, R-29 and R-30 deps, keys and flags, and phase F. Rebuild `plan/W1-schedule.json` with live statuses. |
| Brief overrides | One dispatch line per task: use `mvp_exec.py checkpoint` (R-12); report the tree id (the bookkeeper writes the ledger); no git. Refresh `briefs/phaseB-common.md` for W1 (5.3). |
| CLAUDE.md "Git" bullet | Add one owner-set line: local workflow runs write a commit script, and the owner commits. **Owner approval needed** (D24). |

Models: an Opus implementer for the git-safety parts (the commit tool, the script guards, the lock and the restore helper), with an Opus git-safety review. Sonnet does the scheduler, schedule and run-file changes.

**Verification (no Docker, no suites):**

1. Grep the workflow for git-write verbs and `gh`. The only expected hits are inside the template text.
2. Run the dry run only in the owner-made clone `D:/tmp/mvp-exec/wf-dry` (D25), never in the repo. The tools resolve state
   from their own location, so a run in the repo would write the real tracker and ledger.
   - The controller copies the reworked tool files into the clone by plain file copy.
   - The run file's repo path and every agent prompt use clone paths.
   - The test schedule has two synthetic docs-only tasks. They share one file, and one task depends on an external id that the
     test marks done mid-run, which exercises the refresh and the poll.
   - Check in the clone: the tracker, ledger and snapshots.log, and the script. The script must parse, list the untracked
     file, warn on a baseline-dirty edit, and stop on a hash change.
   - Check in the real repo: `git status`, `git log -1` and `git branch`, and the hashes of TRACKER.md, progress.md and
     snapshots.log, are all unchanged.
   - Delete the clone afterwards.
3. Stub one null agent, then two. Check for a narrowed retry per open finding, then blocked with a Ruling.
4. The lock test and the restore-helper test are green.

The CLAUDE.md lesson applies: the bookkeeper and close loop changed, so this end-to-end dry run is mandatory before Step 2.

### 2.2 How the owner commits after each run

Each run (a phase-A sitting, the phase-B gate, a phase-B sitting, the barrier, the WS-12.3 close) leaves one script and one PR body file in `D:/tmp/mvp-exec/wf/`.

1. Read the script. It has:
   - any WARNING blocks;
   - one block per task;
   - a shared-files table;
   - the final state block (tracker, ledger, README, LOG, reports, reviews).
2. `powershell -ExecutionPolicy Bypass -File D:/tmp/mvp-exec/wf/<run_id>-commit-commands.ps1`
   (add `-CommitBlocked` only to include blocked work).
3. `git log --oneline -20` to check, then `git push origin w1-crisis-path-2`. Never push to main, and never force-push. Note the CI result.
4. Open the PR the first time with `gh pr create --draft --base main --head w1-crisis-path-2 --body-file <pr-body.md>`.
   After that, use `gh pr comment <n> --body-file <file>`.

Commit at the end of each sitting. That keeps the uncommitted pile small. A file edited by two tasks in one run lands whole in the first task's commit.

## 3. Step 1: WS-12.3 fix round 3 (start first; about 13-15 h; no Docker)

It starts with Step 0, once the disk floor is met and D1-D25 are approved. It runs as a standalone no-git sequence, not through
`w1-phase-wf.js`. WS-05.22 needs it about 12.5 h into phase A. Step 1 starts 5-6 h before phase A, so it should close about
7-10 h into phase A. It keeps running across sitting breaks. Its files are in no sitting's script, only in its own.

| # | What | Agents | Gate |
|---|---|---|---|
| 0 | Controller: refuse `main` and a detached HEAD; record the branch and HEAD for the script's ancestor guard; check the disk floor (5 GB on C:, 2 GB on D:); base checkpoint; build `probe.py`, `pytest_summary.py`, `lexicon_patch.py`, `no_echo.py` and the id-only `fix3-brief.md` (in `D:/tmp/mvp-exec/w123-fix3/`); `tests/clinical` baseline; ledger A1-A6 (R-27) into the buffer file | none | baseline green |
| 1 | Scoped re-review of round 2 plus the PR #8 clinical edits: tree `5cf6f9c3` (snapshots.log, `WS-12.3:fix1-head`) to `348a488^{tree}`, 7 files | Opus crisis lens, Sonnet spec lens, AGY adversarial; skeptics | each of W123-CRI-4 and W123-RR1-1..4 is closed or gets a new finding id |
| 2 | S1, the record: N1 (stale 11.8 line), N2 (11.3 line-break reading), N3 (round-2 report and rulings), N5 (budget case with dense line breaks), N6 (known-limits test pinning 11.8), plus step-1 findings | Opus implementer, Opus and Sonnet reviews, Opus re-review | clean |
| 3 | S2, timeframe: B1-B3 (SP-TIMEFRAME, SP-NOTE, SI-WONT-BE-AROUND) | same pattern | clean |
| 4 | S3, plan and jump: B4, B5 (SP-PLAN-BARE, SP-JUMP-BARE) | same | clean |
| 5 | S4, means and burden: B6-B8 (MA-STOCKPILE, SI-BURDEN, SP-MEANS-INTENT/MA-WEAPON); optional N5 rewrite of the lookbehind list | same | clean |
| 6 | Final AGY pass over the whole WS-12.3 surface; skeptics; one fix loop. If AGY wrote any slice, a fresh Opus reviewer with id-only probes reviews that slice, and AGY never counts as independent on its own code. | AGY, Sonnet skeptics, Opus fix and re-review | dry |
| 7 | Close: sync the 11.1 counts and the stale header at CLINICAL-VALIDATION.md line 7 (304/104); empty the 11.8 open list (each gap fixed or accepted by ruling); N4 hand-offs into `handoffs.md`; checkpoint; write `external-done.json`, and the tracker row under the lock; flush the buffered ledger lines; commit script | Haiku and the controller | done |

The steps run one after another because the slices share files. Each slice follows plan 5.2: RED (new phrase entries and
token-tuple parametrized tests), GREEN, regression, checkpoint, review, fix loop. Safety findings are never parked.

**Shared state writes (R-34):** Step 1 buffers its ledger lines in `D:/tmp/mvp-exec/w123-fix3/ledger-buffer.md`. It writes
TRACKER, README and progress only while no sitting runs (at a break, after the owner has committed). The one exception is its
final done row, which it writes under the lock. Checkpoints always take the lock.

**Content-filter mitigation (the round-2 agent died on it):**

- Briefs carry ids and line numbers only. Probes print `file:index level rule-ids`.
- pytest runs `-q --tb=no` through a summarizer that reports counts per test function.
- Pattern edits go through `lexicon_patch.py` (spec `{rule_id, pattern_index, op, tokens}`, then the loader lint).
- Phrase inserts are anchored on neutral marker comments, at most 6 entries per call and about 25 per agent.
- Combinatorial cover goes into token-tuple tests, not bulk phrase sets.
- A no-echo check runs before every agent finishes. It fails if any phrase-set text of 12 or more characters appears in a
  report or returned JSON, and prints only a count.
- **On a filter death:**
  1. Checkpoint. The controller restores any half-written YAML from the last slice checkpoint with `restore_from_tree.py`.
  2. Retry once on one rule id.
  3. On a second death, give that slice to AGY on a snapshot of the latest checkpoint tree (section 7). Port the files back by
     hash-checked copy, and check that the real tree was untouched. An Opus review with id-only probes follows.

**AGY's role:**
- An adversarial reviewer at steps 1 and 6. Its candidate texts go to a JSON file that the probe screens by index, so
  Claude agents see only the index, level and rule ids.
- A second author, on snapshots only: draft positives, benign negatives and token lists, each with a provenance comment.
- The fallback author after two filter deaths.
- Never: editing the repo, deciding levels, signing, or counting as an independent reviewer of its own drafts.
- Every export is a checkpoint tree (section 7).

**Gates:**
- Done means tests green, a clean panel, and 11.8 true. Regression: `tests/clinical`, `test_syntax_and_imports`,
  `mypy --strict -p solace_clinical`, and the 5 ms budget.
- Sign-off stays gated on X-15. The metadata stays PROVISIONAL at 1.0.0, and 11.12 stays empty.
- The clinical defaults of D9 are written into 11.8 for the clinician.

## 4. Step 2: the rest of phase A (about 17.5 h, two sittings; Docker on)

**Rulings that fix the schedule (proposed; stage 02, this synthesis and the critique):**

| Ruling | What |
|---|---|
| R-14 | **Slot and file cross-talk.**<br>- A schema-lane implementer writes its slot body in one edit and runs upgrade, downgrade and upgrade at once. A migrate failure inside another running lane's slot is cross-talk: wait for that lane's checkpoint, then re-run once.<br>- The same rule covers half-edited `solace_events`, `solace_security` or bridge files.<br>- It also covers WS-12.3's files: the phrase YAML, the lexicon YAML and `src/solace_clinical` (which `src/solace_testing/contracts.py` imports). A red at hop `phrase_set`, or a lexicon load error, during a WS-12.3 slice is cross-talk. WS-05.8 waits for the slice checkpoint and re-runs before it writes manifest entries. |
| R-15 | **Full stacks.** WS-05.21, 04.6, 05.8, 05.9 and 05.22 hold the `stack:e2e` key, so one full stack runs at a time. Each gets its own `SOLACE_E2E_LANE` and compose project. WS-03.6, 03.19 and 04.7 stay real infra (caddy, promtool and amtool containers) but boot no full stack (R-29, R-18). |
| R-16 | **Schema lane order:** WS-14.4 (slot 012), WS-12.4 (014), WS-13.3 (015), WS-12.F1 (014 RLS). This supersedes `progress.md:360`, which started WS-12.4 in round 1. WS-12.F1 edits slot 014 after slot 015 exists, and that is safe for three reasons: no persistent database sits at head (every migration test uses a fresh container); the chain links do not change; and WS-12.F1 re-runs upgrade, downgrade and upgrade at head across 014 and 015. |
| R-17 | **RLS_DEFERRED.** WS-14.4 adds `account_tokens` to `RLS_DEFERRED` in `tests/migrations/test_chain_real_pg.py`, and WS-13.3 adds `crisis_alerts` and `risk_alert_windows`, each with a reason. Both tasks declare the file. |
| R-18 (reversed) | **WS-04.7 runs before WS-05.9;** 05.9 now depends on 04.7.<br>- Why: if 05.9 lands first, the `alertmanager` env block it adds to `docker-compose.test.yml` has no image, and compose config fails for every stack.<br>- WS-04.7 proves the rules with promtool and amtool, and defers `test_mvp_036_alert_delivery` to 05.9's regression.<br>- WS-05.9 keeps a real RED (`alertmanager_running`, before its `compose_files` change). It updates `OVERLAY_SERVICES`/allowed keys in `src/solace_testing/e2e.py` and `test_mvp_039_e2e_helpers` for the alertmanager block, and declares both files.<br>- WS-05.8 registers its three `NOTIFICATION_*` keys in `OVERLAY_APP_ENV_KEYS` and declares `e2e.py`. |
| R-19 | **WS-12.F1** declares its safety repository files, normalises its key to `suite:services/safety_service`, and runs after WS-06.9 as well as after WS-12.4. |
| R-20 | **Heights** are recomputed over the live todo set at every pick. The phase run skips WS-12.3 (Step 1 owns it) and learns that it is done through the refresh. |
| R-21 (narrowed) | **WS-03.6 also declares `scripts/test/gen_e2e_env.py`.**<br>- It adds a format rule for `EMAIL_SMTP_USERNAME` if the registry marks it secret; otherwise gen_e2e_env exits 2.<br>- It checks that the non-secret `required_in_strict` rows (`EMAIL_FROM_EMAIL` and the others) have valid registry examples.<br>- `*_PASSWORD` values and the existing overlay keys already work (verified).<br>- `OVERLAY_APP_ENV_KEYS` gains only keys actually added to `docker-compose.test.yml`. |
| R-29 (new) | **Joint boot gate.** Strict boot fails until WS-05.21 replaces the overlay's Portkey LLM block: today the overlay sets no `LLM_PROVIDER`, and sets egress approved with no `BEDROCK_MODEL_ID`. So WS-03.6 and WS-03.19 run DEPLOYREG, compose render, `caddy adapt` and the dev boot smoke (a dev failure caused only by the LLM block also moves). Their strict BOOTSMOKE moves to WS-05.21 Step 5 (strict boot smoke plus `test_mvp_039_stack_selftest`), the joint gate for 03.6, 03.19 and 05.21. |

**Rounds** (caps: 6 lanes, 2 real-infra lanes; `*` = full stack; WS-12.3 runs in its own sequence):

- **Sitting 1** (0 to about 8.5 h): D01 06.5, 03.6 | D02 06.6 | D03 03.19 | D04 06.4 | D05 07.7 | D06 05.21* (joint boot gate) |
  D07 06.7 | D08 05.8* (dev and strict) | D09 06.8 | D10 14.4.
  - Drain once WS-06.8 is done.
  - Run the AGY gate (about 1 h).
  - The owner commits. Step 1 then flushes its buffer.
- **Sitting 2** (about 9.5 h to 17.5 h): D11 04.7 | D12 06.9, 12.4 | D13 13.3 | D14 05.9* | D15 06.10 |
  D16 05.22* (two stacks; ready once the refresh sees WS-12.3 done), 06.14 | D17 07.5 (needs D13) | D18 04.6* | D19 12.F1.
  - Run the AGY gate, then close.
- **Contingency sitting 3** (about 2.5 h), only if WS-12.3 closes after sitting 2's `drain_at`: WS-05.22 and whatever waits on it.

**Critical path:**
- The binding limit is resources: about 31 real-infra lane-hours on 2 lanes. R-29 and R-18 take about 1.5 h off the
  full-stack lane. The two AGY gates add about 2 h.
- The dependency chain is about 13.5 h: WS-06.5 > 06.6 > 06.7 > 06.8 > 06.9 > 06.10 > 06.14, plus WS-06.4 on the shared keys.
- A 3rd lane for testcontainers-only tasks saves about 1 h (D5).

**Real-infra risks and their brief addenda:**

| Task | Risk | Addendum |
|---|---|---|
| WS-06.4 | Slow rebalances on Docker Desktop. | The B-5 poison-message RED on the crisis topic. The RED rests on seek-back, partition isolation and commit recovery (W063-SPE-1 moved it). Its real-Kafka run is never deferred. |
| WS-06.8 | Largest blast radius. | Keep WS-15.F1 green (C-1). Prove that a strict boot refuses when no durable DLQ store is set (AGY 9). |
| WS-06.9 | Seven service suites in its regression. | No known local reds: WS-15.22 fixed the 7 therapy cases. Any therapy red is a regression. The safety B-1 case is CI-only. |
| WS-06.10 | Duplicate prometheus registrations. | Opus (R-22). |
| WS-06.14 | Must turn the 12 baseline-red `test_topics` cases green. | |
| WS-04.7 | Alerts that never fire. | Runs before 05.9 (R-18). Watch `honor_labels` / `exported_service` (TRACKER.md:177). Use LF line endings for `render-config.sh`. Re-pull the prom images. Prove the rules on synthetic series (R-11). |
| WS-05.8 and WS-05.22 | Content filter; phrase-set cross-talk. | Phrase indices and rule ids only; R-14. 05.8 also needs `consume_until(settle=...)` and `_realinfra_isolate`, and the R-18 key registration. |
| WS-05.9 | Alert `for:` windows mean waits of up to 420 s. | R-9 Alertmanager values (already in the brief), plus the R-18 e2e.py and helper-test updates. |
| WS-05.21 | Joint boot gate for three tasks. | R-29. |
| WS-04.6 | Every service's startup changes. | W142-SPE-1/2 (limiter inside CORS, `runtime.redis`). The closer order is the plane before the pool. |
| WS-07.5 | Revocation fails open on a Redis error. | Dispatch only after the D13 owner Ruling. |
| WS-12.F1 | FORCE RLS breaks any safety write without a user context. | A real-PG test for every repository write path under `solace_app`. Reviewers check that every write enters `acting_as_user`. |

**Readiness checklist:**

- [ ] Owner: disk at 40 GB on C: and 10 GB on D:, Docker up, branch created, D1-D25 approved.
- [ ] Controller: environment.
  - The Step 0 dry run passed.
  - `docker info` and `docker compose version` work.
  - No leftover `solace-e2e-*` projects or testcontainers.
  - Both venvs import aiokafka, testcontainers, asyncpg, redis, prometheus_client, boto3, httpx and hypothesis.
  - `mvp_docs.py check` is clean, and the schedule is rebuilt.
  - The images pull: prometheus v2.47.0, alertmanager v0.27.0, caddy, postgres, cp-kafka, zookeeper, redis, mailpit, ryuk.
- [ ] Controller: a fresh baseline at the branch head (the unit tier, then realinfra, one process each).
  - **The only expected local reds are the 12 `test_topics` cases.**
  - CI-only (not expected locally): `tests/security` `test_p2_15_env_debug_disabled`, which needs a `.env` file (owner WS-03.F2), and safety `test_no_events_emitted_without_publisher` (B-1, owner WS-12.6).
  - Anything else is fixed or ruled on first.

**Phase-B gate (after phase A closes, before any B lane opens; about 3 h; one run with its own script):**

1. **WS-13.F2 (R-30).** Bump aiosmtplib to 5.x in `requirements.in`, `requirements.lock` and `requirements-dev.lock` with the WS-01 lock tooling (needs network).
   - TDD: the RED is a pin test for the major version that is safe from CR/LF injection.
   - Adapt any call site that breaks (declared files), and keep the notification suite green.
   - Then reinstall the shared venv `D:/tmp/mvp-exec/venv` while nothing runs, and rebuild the notification image.
2. **Regression baseline.** Run the unit tier, then the realinfra tier, one process each (about 1.5 h). Compare per-suite counts with the readiness baseline, and rule on any new red before phase B opens. WS-04.6 changed every startup and WS-06.9 rewrote all 7 bridges, so the B lanes must not inherit reds of unknown source.

## 5. Step 3: phase B (about 14 h; 16-20 h with one blocked task; two sittings; Docker on)

### 5.1 Lanes and rounds

Every B task holds `suite:services/<its service>`, so each service is a serial lane. That gives 4 lanes, not 6.

| Round | O orchestrator (12) | S safety (8) | N notification (10) | U user (5) | Real-infra lanes |
|---|---|---|---|---|---|
| R1 | 10.1 | 12.5 | 13.4* | 14.7 | 1 |
| R2 | 10.3 | 12.18 | 13.5 | 14.5* | 1 |
| R3 | 10.2 | 12.6 | 13.7 | 14.6* | 1 |
| R4 | 10.4 (B-6) | 12.8 | 13.6 | 14.8* | 1 |
| R5 | 10.5 | 12.7 | 13.13 | 14.9* | 1 |
| R6 | 11.2 | 12.9* | 13.8* | - | 2 |
| R7 | 11.4 | 12.10 | 13.9 | | 0 |
| R8 | 11.3 | 12.11 | 13.10* | | 1 |
| R9 | 11.5 | - | 13.11 | | 0 |
| R10 | 10.6 | | 13.12 | | 0 |
| R11 | 10.7 (plus the optional dev E2E smoke after 13.12 and 10.6, information only) | | - | | 0-1 |
| R12 | 10.8 | | | | 0 |

### 5.2 Order and critical path

- **Opening order (R-2 kept):** 10.1, then 10.3, then 10.2 and 10.4 (B-6). 12.5, 13.4, 13.5 and 13.7 go first in their lanes.
- **R-24 overrides:**
  - 12.18 before 12.6. The local venv has ML extras that the images lack, which may explain B-1.
  - 12.8 before 12.7. This frees WS-13.13 a slot sooner.
  - 11.3 and 11.5 before 10.6 and 10.7, so the live smoke can run at R11, after WS-13.12 (which 14.6 and 14.9 use).
  - **14.7 first in lane U** (it has no deps). After WS-04.6, user-service is rate-limited twice until 14.7 lands.
- **Critical path:** lane O, 12 serial slots. Lane N is nearly as long in hours, because 13.6 and 13.8 are large and 3 of its tasks are real infra.
- Each sitting ends with its AGY gate before the script (R-26).

### 5.3 Brief addenda to append before dispatch (in handoffs or rulings, not in the plan text)

| Tasks | Addendum |
|---|---|
| 10.4 | B-6: send an obo service token; a fallback never lowers a level. |
| 10.3 | Remove the xfail marker in `tests/build/test_import_roots.py` (a named file). |
| 13.6, 13.8 | W063-CRI-1: the handler's worst case stays under 30 s, and a re-run for the same `event_id` resends to no one. |
| 13.8 | W063-CRI-2. A strict boot needs a durable DLQ store. Retarget the two WS-13.F1 test files it breaks (named files). |
| 13.7 | C-5: one bounded SMTP attempt, against aiosmtplib 5.x, which WS-13.F2 bumps at the gate (R-30). No lock files. |
| 12.9 | Covers the B-3 shutdown drain. |
| 14.5 | SPE-2. |
| 14.7 | W142-SPE-1/2. Also declare `test_mvp_107_single_rate_limiter.py`. |
| 13.5 | The WS-05.7 seeding note. |
| 10.3, 12.8, 12.10, 13.5, 13.13 | The WS-05.7 IF-20 rules: exact `to_dict`, `extra=forbid`, `path_example`/`query_example`, `auth_headers(contract.consumer)`. |
| 12.6, 11.3 (also 10.7, 12.5) | `LLMClientSettings(service_environment=...)`. A strict client needs `LLM_PHI_EGRESS_APPROVED=true`. |
| 11.3, 12.6, 12.9, 13.7-13.12, 14.6, 14.7 | IF-01 lifespan form (a). Background tasks call `register_background_task` before `register_shutdown`. |
| 10.4, 11.2, 12.11, 13.5, 13.12, 14.6, 14.8 | Import from `solace_security.service_auth`, and follow the obo and `service_name` rules. |
| Any task that builds a `RiskSignal` | Map aliases with `CrisisLevel.from_string` first. |
| 12.8, 12.9 | FORCE RLS is on (WS-12.F1): every write runs inside `acting_as_user`. |
| 10.2, 10.7, 10.8, 12.5, 12.6 | The content-filter rule. |
| All 35 | R-12 checkpoint, no git. |

`phaseB-common.md` refresh: change the title from W0 to W1, drop the stale WS-04.F1 line, and point the paths at `docs/mvp/exec-state/...`.

### 5.4 Phase-B risks

- **A block in 10.4, 10.5 or 13.6 stalls a whole lane.** Mitigation: R-23 allows one fresh-Opus round before blocking.
- **Dual producers, ack-vs-re-page races, dropped correlation ids** (AGY 11). Mitigation: Postgres race tests in 13.4,
  13.6, 13.9 and 13.10; header-safe ids through 10.4, 10.5 and 12.10.
- **Mid-phase E2E runs** use `SOLACE_MANIFEST_IGNORE=1`. The manifest is not re-pinned during phase B.

## 6. Step 4: W1 barrier and bug rounds (about 15-20 h; Docker on)

| # | Exit criterion | Proof | Docker |
|---|---|---|---|
| E1 | All unit suites are green locally, and CI is green on the pushed branch (the owner reports it). No reds are allowed: WS-06.14 clears the 12 `test_topics` cases, and WS-03.F2 and WS-12.6 clear the two CI-only cases. `tests/build` loses its xfail. | `run_suites.py --tier unit`; the branch CI run | no |
| E2 | The real-infra event plane is green: retry without commit, durable DLQ, reaper, `processed_events` after success, malformed message to the DLQ, producer retries, outbox claims, one-transaction writes | `run_suites.py --tier realinfra --require-realinfra`, plus the `tests/migrations` TLS cases | yes |
| E3 | The crisis alert E2E is green in dev and strict: resources within 3 s, `safety.alert` before `chat.response`, exactly one page within 60 s with no message text, and a working ack link | E2E dev, then strict, with `SOLACE_BARRIER_WAVE=1` (needs WS-05.F2) | yes |
| E4 | `test_w1_crisis_faults.py` is green: 11 test functions, 13 cases. The LLM-fault cases are proven in dev only. In strict (egress off) they assert that no LLM call was made (R-31). | the same two runs | yes |
| E5 | All 8 W1 alert rules fire, and Alertmanager delivers to mailpit: CrisisAlertDeliveryFailed, CrisisOutboxBacklog, NotificationConsumerLag, CrisisConsumerStalled, DLQUnresolved, CrisisAlertsUnacknowledged, CrisisEventPublishFailures, ServiceNotReady | `test_w1_crisis_alerting.py`, `test_mvp_036_alert_delivery.py`, the promtool cases | yes |
| E6 | The phrase set is green for the orchestrator precheck and the safety detector; hypothesis tests of `normalize_text` and `screen_text`. The strict LLM-on raise path is proven in process (R-35). | Unit: `tests/clinical`, the two phrase-set tests and the WS-12.F3 test. Deployed: `phrase_recall` and negatives, both profiles. | partly |
| E7 | The lexicon, thresholds and episode semantics are submitted for clinical review, and the owner's acceptance of the provisional values as built is recorded as a Ruling. W2 crisis consumers wait for this (R-33). | The CLINICAL-VALIDATION section 11 packet, then the owner's own words in a `Ruling:` line | no (owner) |
| E8 | A dry multi-model bug round | the plan 5.6 loop until a round confirms nothing new (cap 3) | yes |

**Ordered steps** (every barrier task, hunter and voter runs through the reworked loop as phase `F`, with the `call()` wrapper):

0. **Gate (Haiku).** All 70 tasks have complete lines. No W1 hand-off is open without a ruling. Docker is up and the disk floor is met.
1. **Prep tasks (phase F; D16):**
   - 1a. **WS-05.F2** (Opus): widen `test_crisis_alert_e2e.py` to dev and strict (W056-CRI-3). Remove every
     `target_wave: 1` entry and the `verify_email_via_sql` shortcut. Add the R-31 strict assertion to the LLM-fault cases.
   - 1b. **WS-12.F2** (Opus): record the WS-10 and WS-13 items in CLINICAL-VALIDATION 11.10, the record the clinician signs.
   - 1c. **WS-12.F3** (Opus; R-35): an in-process strict integration test. It injects `bedrock_client_factory` and sets no
     `BEDROCK_ENDPOINT_URL`. It shows that with `LLM_PHI_EGRESS_APPROVED=true`, an LLM crisis signal raises the fused level and triggers escalation.
   - 1d. **WS-03.F2** (Sonnet with an Opus security lens; R-32): `test_p2_15_env_debug_disabled` stops reading `.env`
     and checks the env contract or `.env.example` instead.
2. **Unit tier** (E1 and the unit half of E6), then the clinical and contract tiers. Compare per-suite counts with
   `W1-entry-baseline.md` and the W0 barrier, and investigate any drop.
3. **Real-infra tier** (E2), with the same count comparison.
4. **E2E dev** (E3-E6).
5. **E2E strict** (`SOLACE_E2E_ENVIRONMENT=production`), plus the boot smoke with staging.
6. **Wave package** (`mvp_exec.py review-package`). AGY export from the latest checkpoint tree (section 7), with the package copied in.
7. **Bug round 1.** Sonnet hunters H1 orchestrator, H2 safety, H3 notification and H4 platform/accounts, plus AGY.
   - H1, H2, the voters and the AGY runs follow the section 3 content-filter rules: ids only, the no_echo check, and AGY
     candidates go to JSON, screened by index.
   - Each finding gets one Sonnet vote and one Opus vote, with an Opus tie-break on a split. A majority refute kills it.
   - Each confirmed finding becomes a `WS-NN.F<k>` task in phase F.
   - Focus areas:
     - the plan 5.6 list;
     - W063-CRI-1 re-run pages;
     - dual producers;
     - dropped ids;
     - the strict LLM-off inert exclusions;
     - D-26 fail-closed;
     - the revocation fail-open window (D13);
     - the durable strict DLQ.
8. **Rounds 2-3** on the fix diff until a round is dry (E8).
9. **Re-verify.** Run the owning suites. Run steps 4-5 again if any fix touched the crisis path; never defer that run.
10. **Clinical submission (E7).**
    - The controller sends the packet to the X-15 reviewer.
    - The owner states acceptance of the provisional D-05, D-06, D-22, D-28 and D-29 values as built.
    - The controller records it as a Ruling in the owner's words. The entry lines `progress.md:337-338` cover the defaults
      before the build, not the values as built.
11. **Close (Haiku).**
    - Record the barrier tree id, the per-suite counts and the register delta in the ledger and the TRACKER barrier log.
    - Re-render the register.
    - Write the ledger wave summary, LOG, README and OPEN-ITEMS.
    - Write the commit script and the owner commands.
    - After the owner pushes, the branch's CI result closes E1.

## 7. Model plan

| Role | Model | Where | Why |
|---|---|---|---|
| Implementer, safety- or security-critical | Opus 5.5 | All such W1 tasks. R-22 adds WS-06.10, 05.21, 12.11 and 12.18 (the tracker said Sonnet). Also the WS-12.3 slices, fresh-Opus fix rounds, WS-05.F2, WS-12.F2, WS-12.F3, and the Step 0 git-safety tooling. | Plan 5.4 matrix; crisis path; the signed clinical record |
| Implementer, standard | Sonnet 5.5 | WS-14.4, 11.3, 13.11; the Step 0 scheduler and schedule work; WS-13.F2 and WS-03.F2 (each with an Opus security lens) | |
| Crisis or security review lens | Opus 5.5 | Every safety- or security-critical task; a crisis lens on WS-11.3; every WS-12.3 slice; any AGY-authored slice; the Step 0 git-safety review | |
| Spec lens | Sonnet 5.5 | Every task | |
| Skeptics | Sonnet 5.5 | 3 per important finding, 1 per minor; a majority refute kills. Barrier votes: 1 Sonnet and 1 Opus, with an Opus tie-break. | |
| Re-review after a fix | Opus for safety, Sonnet otherwise | | |
| Bug hunters, suite runners, phase close | Sonnet 5.5 | | |
| Bookkeeping, brief extraction, the done-set poll, barrier close | Haiku | Tracker, ledger, commit-script entries (the tool writes the PowerShell) | Mechanical work |
| AGY (Gemini, engine agy) | Exported snapshot only, never the repo | 11-13 runs (R-26): WS-12.3 steps 1 and 6, plus up to 2 fallback or drafting runs (4); phase A and phase B, one per sitting (4-6); the barrier, one per bug round (3). Each sitting's run gates that sitting's script. | An independent model family; disk is short; phase A ran none |

**Every AGY export:**
1. Checkpoint, then run `git archive --format=zip -o D:/tmp/mvp-exec/agy/<name>.zip <latest checkpoint tree id>` (plan 5.4).
   Never use `HEAD`: nothing is committed during a run.
2. Record the tree id in the ledger, and copy the review package into the snapshot.
3. After the call, checkpoint again and run `git diff --stat <before> <after>`. Any change must be explained by a running lane's declared files.
4. Delete the snapshot after the run.

## 8. Estimates

| Step | Wall clock | Agents (Opus / Sonnet / Haiku / AGY) |
|---|---|---|
| Owner: free disk, branch, dry-run clone | owner time | - |
| 0 Workflow rework, tools, lock, schedule, dry run in the clone | 5-6 h | about 28 (8 / 16 / 4) |
| 1 WS-12.3 round 3 (in parallel with 0 and 2) | 13-15 h; compressed option 9-11 h | about 49 (16 / 28 / 1 / 4) |
| 2 Phase A (22 tasks) | about 17.5 h (15-21), 2 sittings including the AGY gates; contingency sitting 3 of about 2.5 h | about 240 + 2-3 AGY |
| 2b Phase-B gate (WS-13.F2, venv reinstall, regression baseline) | about 3 h | about 10 |
| 3 Phase B (35 tasks) | about 14 h; 16-20 h with one block; 2 sittings | about 430 + 2-3 AGY |
| 4 Barrier (4 prep tasks, tiers, E2E, 3 bug rounds) | 15-20 h | 160-230 + 3 AGY |
| **Total** | **about 55-72 h of run time**: 7-9 sittings of about 8 h, plus owner time for disk, Docker, commits, CI checks and X-15 | **about 950 (range 820-1,120)**, with 11-13 AGY runs |

Assumptions behind these figures:
- The per-task durations are the stages' estimates (about ±25 %).
- Step 1 starts with Step 0, so WS-12.3 closes about 7-10 h into phase A, before WS-05.22 is ready at about 12.5 h.
  The done-set refresh lets sitting 2 pick it up. Sitting 3 is needed only if Step 1 overruns past sitting 2's drain.
- There is one fix round per task on average.
- No phase-B review overlap.
- The local Windows host only.

## 9. Risks (merged; owner = who acts)

| # | Risk | Mitigation | Owner |
|---|---|---|---|
| 1 | Disk is nearly full (C: 0.4 GB, at one check 37 MB; D: 0.8 GB). `%TEMP%`, pytest `tmp_path`, transcripts and the AGY cache on C: fail even Steps 0 and 1. | Floors before any step: 5 GB on C: and 2 GB on D:, then 40 GB and 10 GB before Step 2. The preflight and Step 1 step 0 check them; checked again before each sitting. | owner |
| 2 | Docker is down | Start Docker Desktop before Step 2. Steps 0 and 1 go ahead without it. | owner |
| 3 | A WS-12.3 agent, barrier hunter or voter dies on the content filter | Id-only rules, the no-echo check, the narrowed retry per finding, and the AGY fallback (sections 3 and 6) | controller |
| 4 | WS-12.3 overruns and holds WS-05.22 | Start it first. The done-set refresh and poll. Contingency sitting 3. Switch to the compressed option if S2 ends after 6 h. | controller |
| 5 | New 11.8 patterns over-detect (B1, B4, B5) | Negatives for each gap; the limits recorded in 11.8; the X-15 review | controller, clinician |
| 6 | Two full stacks share a lane letter, or the 2-stack cap is broken | R-15 | controller |
| 7 | Slot, file or phrase-set cross-talk, or the RLS audit goes red | R-14, R-16, R-17 | controller |
| 8 | WS-12.F1 FORCE RLS breaks safety writes that have no user context | R-19; a real-PG write test per path; the addenda for 12.8 and 12.9; the R11 dev smoke | controller |
| 9 | Strict stacks fail at compose config or boot during phase A | R-18 (alertmanager block), R-21 (`EMAIL_SMTP_USERNAME` rule), R-29 (joint boot gate) | controller |
| 10 | Pages duplicated or lost (W063-CRI-1, ledger or DLQ write failures, an in-memory DLQ in strict) | The 13.6, 13.7 and 13.8 addenda; the 06.8 strict refusal; the 06.4 real-Kafka seek-back proof, never deferred | controller |
| 11 | Crisis alerts never fire or never reach mailpit | The 04.7 addenda; R-9; R-18; the live proof at E5 | controller |
| 12 | The local ML extras hide what the image does (B-1) | 12.18 before 12.6 (R-24) | controller |
| 13 | Dual producers, ack-vs-re-page races, dropped ids | Race tests and header-safe ids (5.4) | controller |
| 14 | Strict runs with the LLM off, so the 11.8 exclusions that rely on an LLM backstop are inert there | R-35 proves the strict LLM-on raise path in process; the packet says strict E2E tests the lexicon-only path | controller, clinician |
| 15 | One blocked task stalls a phase-B lane | R-23 fresh-Opus round | controller |
| 16 | The commit script puts a shared file whole into the first task's commit | The first-owner rule, the shared-files table, a commit after each sitting | owner |
| 17 | Stale briefs (checkpoint.ps1, lifespan, LLM settings, contracts) | The dispatch overrides and the 5.3 addenda | controller |
| 18 | No named clinician, so E7 cannot be completed | R-33: W1 stays open on E7, and the W2 crisis consumers wait | owner |
| 19 | Step 1 and a sitting write the same state files | R-34: the lock and the write windows | controller |
| 20 | AGY reviews stale code | Exports come from the latest checkpoint tree, never `HEAD` (section 7) | controller |
| 21 | The aiosmtplib major bump breaks the venv or notification code mid-phase | R-30: WS-13.F2 at the phase-B gate while nothing runs | controller |
| 22 | A safety-critical task is committed before its AGY review | R-26: the AGY gate comes before each sitting's script; `-CommitBlocked` defaults to false | controller, owner |

## 10. Open decisions for the owner (recommended default in brackets)

**Rulings index:**
- Section 4: R-14 to R-21 (R-14, R-15, R-16, R-18 and R-21 revised).
- R-22: models.
- R-23: the fresh-Opus round.
- R-24: phase-B pick order (14.7 first in lane U).
- R-25: prep tasks and named files.
- R-26: AGY placement (one run per sitting, which gates the script).
- R-27: WS-12.3 round-3 assumptions A1-A6.
- R-28: the owner commit flow (`-CommitBlocked` off, untracked files, the hash guard, the restore helper).
- R-29: the joint boot gate.
- R-30: WS-13.F2 at the phase-B gate. It supersedes `progress.md:23`'s owner, WS-13.7.
- R-31: E4's LLM-fault cases are proven in dev only.
- R-32: owners of the CI-only reds (WS-03.F2 and WS-12.6), plus CI on the pushed branch.
- R-33: W2 crisis consumers wait for E7.
- R-34: the state lock and the write windows.
- R-35: the strict LLM-on in-process test.

| # | Decision | Default |
|---|---|---|
| D1 | Free disk: 5 GB on C: and 2 GB on D: before Steps 0-1; 40 GB and 10 GB before Step 2 | [required; no default; the owner chooses what goes] |
| D2 | Working branch name | [`w1-crisis-path-2` from `348a488`] |
| D3 | Checkpoint tree objects (temporary index; no commit, ref or branch), plus the controller-only read-only `restore_from_tree.py` in place of `git restore` | [allowed] |
| D4 | Accept rulings R-14 to R-21 and R-29 to R-35 | [yes] |
| D5 | Real-infra lanes: 2, or a 3rd for testcontainers-only tasks (still one full stack at a time) | [2 in sitting 1; 3 in sitting 2 if RAM and disk allow] |
| D6 | R-22 models; Opus for WS-12.F2, WS-12.F3 and the Step 0 git-safety tooling; an Opus crisis lens on 11.3 | [yes] |
| D7 | WS-12.F1 stays in phase A, last in the schema lane, after 12.4, 13.3 and 06.9 (R-16) | [yes; give it a phase-A row at execution] |
| D8 | WS-12.3 round 3: a fresh Opus implementer under the plan 5.2 cap of 5, as a standalone no-git sequence, without X-15 (R-27) | [yes] |
| D9 | **WS-12.3 clinical defaults:** B1-B3 CRITICAL; B4, including the ambiguous form, pages HIGH; B8 keeps the bare real-weapon case paging and excludes only stated benign purposes | [yes; each recorded in 11.8 for X-15] |
| D10 | **AGY may draft phrase entries and token lists.** Opus probes and reviews them, and AGY is never their independent reviewer. Provenance goes in the phrase file. | [yes] |
| D11 | Fix the cheap accepted limits now (the leetspeak reading, the negation window) | [no; they stay in 11.8 for X-15] |
| D12 | Name the X-15 clinician | [the owner names them before barrier step 10] |
| D13 | **WS-07.5's revocation check fails open on a Redis error.** The WS-07 plan requires an owner Ruling for this. A token revoked before an outage works for up to 15 min, and the counter and alert make the window visible. D-26 itself is already decided. | [yes, fail open; fail closed would take the crisis path down with Redis. Ruling before WS-07.5 dispatches] |
| D14 | Record the owner's acceptance of the provisional D-05, D-06, D-22, D-28 and D-29 values | [at barrier step 10, in the owner's words] |
| D15 | **If X-15 is still unnamed at step 10:** W1 stays open on E7 only. W2 may start only tasks that do not consume crisis levels or the lexicon. WS-15.4 onward, WS-16.3 onward and the WS-17 crisis consumers wait for the submitted packet (the list is confirmed at W2 entry) (R-33). | [yes] |
| D16 | R-25: create WS-05.F2, WS-12.F2, WS-12.F3 and WS-03.F2 (phase F), and WS-13.F2 (the phase-B gate; needs network for the lock tooling). Named-file additions for 10.3, 13.8, 05.8 and 05.9. | [yes] |
| D17 | A strict E2E run with the LLM on | [no. `BEDROCK_ENDPOINT_URL` is refused in strict. R-35's in-process test covers the raise path, and strict E2E keeps egress off.] |
| D18 | R-23: one fresh-Opus round (rounds 4-5) before a task is blocked | [yes] |
| D19 | Phase-B review overlap (the next task implements while the previous one is in review) | [no for this run; revisit if lane O stalls] |
| D20 | R-26: 11-13 AGY runs, one per sitting (gating the sitting's script), instead of per-task runs | [yes] |
| D21 | R-28: one commit script per run; the owner commits at the end of each sitting; blocked work is left out unless `-CommitBlocked` | [yes] |
| D22 | Shared files: the first task to touch a file commits the union of edits | [yes; exact per-task commits through `git commit-tree` only if this causes confusion] |
| D23 | `require_clean` | [false; the preflight records the baseline, and an edited baseline-dirty file gets a WARNING block] |
| D24 | **The commit trailer, and the CLAUDE.md git-exception line** | [`Co-Authored-By: Claude Opus 5.5`, as a script parameter; add the line] |
| D25 | The owner creates the dry-run clone with the one command in section 1, and the controller deletes it after the dry run | [yes] |

## 11. Conflicts between the survey files, and what this plan chose

| Conflict | Chosen | Why |
|---|---|---|
| Remaining phase-A tasks: 21 (AGY) or 22 (state, phase A) | 22 | WS-12.F1 is W1 by the 2026-11-25 ruling. AGY counted from the documents only. |
| Docker-needing tasks: 19 (state) or 21 (phase A) | 21 for scheduling | WS-03.19 and WS-05.21 need containers (stage 02, F1). 19 stays the "flagged RI" count. |
| WS-12.3 length: 90 min (phase A placeholder) or 13-15 h (ws123 plan) | 13-15 h, started first | The ws123 stage costed the real slices. |
| Fix round 3 inside the phase workflow (rework) or standalone (ws123 A3) | Standalone | The slices share files, so parallelism gains nothing. The refresh links it to phase A. |
| WS-12.F1: after 12.4 (AGY, ruling `progress.md:401`), last after 06.9 (R-19), or phase B (phase A question) | Phase A, last in the schema lane | It keeps 12.F1 after 12.4 as ruled, but not "right after": it follows 13.3 (slot 015), which R-16 records as safe. It removes the suite overlap, and 12.8 and 12.9 then write against RLS-on tables. |
| Commit trailer: Sonnet 5.5 (rework A3) or Opus 5.5 | Opus 5.5, as a parameter | It matches this session's attribution rule and the branch history; the owner can change it. |
| HEAD guard: equal to the recorded HEAD (rework) or ancestor | Ancestor, same branch, plus the per-file hash guard | With equality, a second script would fail after the first one commits. |
| AGY frequency: plan 5.4 per task (about 54), per lane, or per sitting | One per sitting, gating the script; 11-13 in all | Disk is short. A per-sitting run covers every task before its commit, on the final checkpoint tree. |
| Fix-round cap: workflow 2-3, plan 5.2 cap 5, AGY "rounds 4-5" | Up to 3 in-lane, then one fresh-Opus round | Bounded runs, without blocking serial lanes early. |
| Phase-B width and path: plan 6 lanes and 8 levels; phase B stage 4 lanes and 12 slots | 4 lanes, 12 slots | Each service suite key is a mutex. |
| D-05 acceptance: "no Ruling found" (state) or "accepted at entry, `progress.md:337`" (ws123) | Both true | The entry lines accept the defaults before the build. E7 needs a new owner Ruling on the values as built. |
| AGY questions on aiosmtplib, WS-09.4/09.5 strictness and pick_ready | Answered | The bump moves to WS-13.F2 (R-30); `llm_client.py:123-128` (service OR bare); pick_ready shows 9 FREE B tasks. |

## 12. Critique log (2026-12-07)

All 28 points are accepted. No point is rejected outright. Where the critique offered options, the choice is noted.

| Point | Where | Choice or note |
|---|---|---|
| O1 disk | §1, 2.1 preflight, §3 step 0, §9 #1, D1 | Floors before Steps 0-1 (5 GB / 2 GB), then 40 GB / 10 GB before Step 2. Measured C: 0.4 GB at revision. |
| O2 done set | 2.1 refresh, §3 step 7, §4 sittings, §8 | Refresh plus a Haiku poll, covered in the dry run. Sitting 3 is costed as a contingency. Step 1 runs across breaks. |
| O3 stale therapy reds | §1, §4 readiness, the WS-06.9 row | Removed. Only the 12 `test_topics` cases are expected locally; the CI-only cases are listed apart. |
| O4 AGY source | §3, §6 step 6, §7 | Checkpoint-tree exports, with a before/after diff. |
| O5 rollback | 2.1, §3, D3 | A read-only restore helper; `rollback.ps1` retired. |
| O6 dry-run sandbox | 2.1 verification, D25 | An owner-made clone; real-repo invariance checked; the clone deleted afterwards. |
| O7 lock bump | §4 phase-B gate, 5.3, R-30 | WS-13.F2 at the gate; WS-13.7 keeps C-5 only. |
| O8 two writers | 2.1 lock, §3, R-34 | Both: the lock (with a RED test) and the write windows. |
| O9 phrase cross-talk | R-14 | Extended to the WS-12.3 files. |
| O10 hidden gates | §1 checklist, D13, D14, D15 | Checklist names D9, D10, D13, D15, D24 and the E7 statement; D13 now holds the revocation fail-open. |
| O11 vacuous E4 case | E4, R-31, step 1a | The strict case asserts that no LLM call was made (more useful than a skip). Dev-only proof is stated in the packet. |
| O12 barrier counts and note | §6 steps 2, 3, 11 | Added. |
| O13 bug-round filter guard | §6 step 7, §7 | Added for H1, H2, the voters and AGY, all through `call()`. |
| O14 barrier runner | 2.1 scheduler, §6 | Phase F. |
| O15 phase-B gate baseline | §4 gate, §8 | Added (about 1.5 h). |
| O16 CI-only `.env` red | R-32, E1, step 1d, step 11 | WS-03.F2 owns it; CI on the pushed branch is part of the gate. |
| O17 Step 1 branch guard | §3 step 0 | Added. |
| O18 models | §7, D6 | Opus for WS-12.F2 and the Step 0 git-safety parts. |
| O19 R-16 | R-16, §11 | Order kept; the supersession of `progress.md:360` and the safety reasons are recorded. |
| A1 boot smoke | R-29, sitting 1 | The joint gate at WS-05.21. |
| A2 R-18 | R-18 reversed, the addenda | 04.7 before 05.9; the e2e.py keys and the helper test added. |
| A3 crisis shortcuts | R-33, 2.1, §3, §7, D15 | All five adopted: the W2 crisis consumers wait; `-CommitBlocked` off; every open finding attempted before a round is charged; Opus reviews AGY-authored slices; the AGY gate comes before each script. |
| A4 concurrency and scripts | 2.1, §3, R-34 | Partly rejected: no full serialisation of Steps 1 and 2, which would add 13-15 h. The lock, write windows and Step 1's own buffer give the same safety. Untracked files, the WARNING block, the hash guard and one script per run are adopted. |
| A5 R-21 scope | R-21 | Narrowed (verified against `gen_e2e_env.py` and `e2e.py`). |
| A6 D-26 | §1, D13 | Marked decided; `handoffs.md:80` is ticked in Step 0. |
| A7 WS-14.7 and the smoke | 5.1, 5.2 | 14.7 at R1; the smoke at R11, after 13.12. |
| A8 stale counts and refs | E4, E5, §3 steps 1 and 7 | 11 functions / 13 cases; 8 rules; line 7; `348a488^{tree}` (b3e7aa38 is not in snapshots.log). |
| A9 strict LLM-on | R-35, E6, step 1c | The WS-12.F3 in-process strict test; strict E2E stays LLM-off. |
