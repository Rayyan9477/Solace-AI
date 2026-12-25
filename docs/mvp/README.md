# Solace-AI MVP program: tracking hub

This folder is the persistent record of the MVP remediation program. The program makes the Solace-AI backend releasable as the confirmed "Pilot + enterprise basics" MVP: a single-host pilot with real users, every message safety-screened, crisis alerts that reach an on-call clinician, encrypted per-user PHI and working deletion, plus backups with a tested restore, MFA, an audit trail and per-environment secrets.

The **method** is in the [master plan](../superpowers/plans/2026-10-18-mvp-remediation.md). **What is decided, what is done and what is still open** lives here.

## Current state

*Edit this section by hand when the phase changes. Last updated 2026-12-25 08:20 UTC. Full handover for a new session: [exec-state/HANDOVER.md](exec-state/HANDOVER.md).*

- **Phase:** W0 passed (barrier tree `fe7022d`, 2026-11-24). W1 is open: 49 of 69 tasks are done (without the F tasks), and WS-12.3 (crisis lexicon v1) is in its last part and closing batch. No W1 chat task is on the branch yet: they are held patches. W2 is 1 of 77 and W3 is 0 of 64; both are being built and held. Work is on branch `claude/sleepy-bell-1va8qc` (HEAD `8138c09`, pushed; the W3 landing step 1 is `756e308`). `main` is `1a720d3` and is untouched.
- **Counts (08:20 UTC, from the task rows in TRACKER.md):** 230 of 334 done (W0 65, W1 69 of 70 with WS-12.3 open, W2 55 of 77, W3 41 of 64); 46 held in review; 10 in progress; 48 not started. 158 files in `exec-state/pending/`.
- **Decided today (owner, 2026-12-23):**
  - The provisional crisis values are accepted for building (gate R-33 open).
  - Clinician sign-off (X-15, X-04) comes after a controlled launch.
  - D13: the shared revocation check fails open on a Redis error for access and service tokens, and refuses refresh and API-key tokens.
  - Target: W1 to W3 engineering by 2026-12-25 19:00 UTC, with quality first.
- **All W2 tasks are built, reviewed and held** (WS-11.15 and the WS-15.9 redesign were the last). Joined in `w3s3` with all held W3 work. **Regression of snapshot `w3run`:** 39 suites, about 26,000 tests, 3 reds (2 known: the therapy case waiting for the lexicon and `test_mvp_008` in worktrees; 1 corrected). **The full orchestrator suite must be rerun on `w3s3` before landing.** **Running:** WS-12.3 last recall round (`lexrev`), WS-16.13, WS-15.13 with WS-15.16, early W4 (WS-03.9 with WS-03.16, WS-08.16 with WS-08.17 and WS-05.18a, WS-16.16 with WS-16.17). **Order:** lexicon lane, W1 landing step 2, live runs (dev, strict, phrase recall, staging smoke), W1 barrier; then W2 and W3 together from `w3s3`; then W4 and W5. **Owner:** weekly usage is no longer a limit; keep other tasks going when something needs the owner. Dates: W1 on 25 December (evening, Pakistan time), W2 on 26, W3 on 27.
- **Next:** WS-12.3 final round, then W1 landing step 2, the live runs and the W1 barrier; then the W2 landing step 2 and the W3 landing step 1 (the commit at about 22:05 UTC); then W4 and W5 after W3 (see HANDOVER sections 4 and 5).
- **Owner actions open:** X-05 (named on-call clinicians; blocks go-live), X-07 (public age keys by the end of W3), X-14 (cloud egress host), X-01, X-03, X-06, X-08 and X-09. See [OPEN-ITEMS.md](OPEN-ITEMS.md).

## Progress

<!-- mvp:summary:start -->

- Tasks done: **230 / 334** (active 56, blocked 0, deferred 0).
- Register entries fixed: **231 / 351**.
- Per-wave and per-workstream counts: [TRACKER.md](TRACKER.md).

<!-- mvp:summary:end -->

## Documents

| File | Holds | Updated by | When |
|---|---|---|---|
| [DECISIONS.md](DECISIONS.md) | All 31 owner decisions: the answer, the original recommendation, the tasks gated on it, the plan impact, and sign-off fields | the owner and the controller | when a decision or sign-off changes |
| [TRACKER.md](TRACKER.md) | One row per task with its Status, grouped by wave and phase; the barrier log | the controller (via `tools/mvp_docs.py`) | when a task changes state; at each barrier |
| [OPEN-ITEMS.md](OPEN-ITEMS.md) | Owner actions (X-xx), sign-offs and risks (R-xx) | the owner and the controller | when an item changes |
| [LOG.md](LOG.md) | Dated history: decisions, plan changes, barriers | the controller | at every notable event |
| [../MVP-ISSUE-REGISTER.md](../MVP-ISSUE-REGISTER.md) | The binding issue list (356 entries); its status column is derived from TRACKER.md | the controller (re-rendered) | at each barrier |
| [Master plan](../superpowers/plans/2026-10-18-mvp-remediation.md) | Scope, decisions snapshot, waves, execution protocol, risks | re-rendered from the plan sources | when the plans change |
| [Workstream plans](../superpowers/plans/2026-10-18-mvp-remediation/) | The 18 plans with every task's failing test, files and interfaces | planners | when a task changes |

## How to update

- **A task changes state:** `python docs/mvp/tools/mvp_docs.py set WS-NN.K <status> --note "<tree id or reason>"`. The statuses are `todo`, `in-progress`, `review`, `fixing`, `done`, `blocked` and `deferred`. The command recounts this page and the tracker.
- **A wave barrier passes:**
  1. Fill the row in TRACKER.md's barrier log: tree id, zip, test counts, register delta.
  2. Add a LOG.md entry.
  3. Re-render the register.
  4. Copy the barrier zip off the machine (commits on the branch are also durable).
- **A decision changes:** edit its entry and history in DECISIONS.md, then add a LOG.md line. The controller records a ledger Ruling and updates the affected tasks before they run.
- **An owner action or sign-off completes:** set its Status, date and evidence in OPEN-ITEMS.md (and the sign-off field in DECISIONS.md), then add a LOG.md line.
- **The plans change** (for example, new fix tasks from a bug-finding round): `python docs/mvp/tools/mvp_docs.py build`. This adds the new rows as `todo` and keeps every existing status. `check` reports drift between the plans and the tracker.

The interpreter for these commands is the program venv `D:\tmp\mvp-exec\venv\Scripts\python.exe` once it exists. Until then use `C:\Users\rayyan.a\AppData\Local\anaconda3\python.exe`; the tools use the standard library only.

## Where the working state lives

- **In the repo (persistent):** this folder, the plans and the register.
- **Outside the repo (`D:\tmp`, not persistent):**
  - the execution ledger, briefs, reports and checkpoint log (`D:\tmp\mvp-exec\`);
  - the program venv;
  - the planning generators (`D:\tmp\mvp-plan\`).
- **Backups in the repo:** copies of the execution tools and the planning generators are kept in [tools/exec/](tools/exec/) and [tools/planning/](tools/planning/). If `D:\tmp` is lost, copy them back. The planning scripts expect `D:\tmp\mvp-plan`, and the execution tools expect `D:\tmp\mvp-exec\tools`.
