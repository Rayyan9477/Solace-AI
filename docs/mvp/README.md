# Solace-AI MVP program: tracking hub

This folder is the persistent record of the MVP remediation program. The program makes the Solace-AI backend releasable as the confirmed "Pilot + enterprise basics" MVP: a single-host pilot with real users, every message safety-screened, crisis alerts that reach an on-call clinician, encrypted per-user PHI and working deletion, plus backups with a tested restore, MFA, an audit trail and per-environment secrets.

The **method** is in the [master plan](../superpowers/plans/2026-10-18-mvp-remediation.md). **What is decided, what is done and what is still open** lives here.

## Current state

*Edit this section by hand when the phase changes. Last updated 2026-12-27 02:29 UTC. Full handover for a new session: [exec-state/HANDOVER.md](exec-state/HANDOVER.md).*

- **Phase:** W1, W2 and W3 are complete on the branch (W3 at `f34d8ec`; clean-up at `223ab09`). W4 is in its final stage in the tree `w4fix` (head `361b47e`). HEAD is `298f2e4`. `main` is `1a720d3` and is untouched; no merge to `main` now; clinical sign-off later.
- **Joined in the W4 tree since the last batch:** WS-03.F6; WS-01.11 code half (coverage gate; the controller measures the floors on the final W5 tree, and its CI job is red on purpose until then); WS-15.F4 (technique names sealed; merge tests 14080 passed).
- **Test round of the W4 tree, part 2:** 34 groups, 19,979 passed, 0 failed. Container tests now run in CI: `tests/deploy` 1192, `tests/bootstrap` 942, `tests/solace_testing` 1332; all green.
- **WS-06.F9 (the Kafka client that died):** code final; a race in its own new test is in fix round 2. Live proof: 8 of 8 restarts and 4 of 4 boots with Kafka down passed; 3 runs left.
- **WS-12.F5:** closing round 2, the last long test run.
- **Left for the W4 landing:** join WS-06.F9 and WS-12.F5; the crisis parts live with the final word list; the last part of the test round; landing on the session branch.
- **Owner:** no merge to `main` now; clinical sign-off later. ETA told to the owner: W4 on 27 December, afternoon or evening Pakistan time.
- **Tracker (the controller's), 02:29 UTC:** 276 of 334 done; 56 held in review; 1 in progress; 1 not started. 198 files in `exec-state/pending/`.
- **Waiting for the owner:** X-07 (two custodians for the key escrow drill; public age recipients for SOPS); WS-12.13 (deletes about 20 unused files); X-05 (named on-call clinicians; blocks go-live); AWS details and clinician names at the end of W5; clinical sign-off later; X-06 (legal); merge to `main`.

## Progress

<!-- mvp:summary:start -->

- Tasks done: **276 / 334** (active 57, blocked 0, deferred 0).
- Register entries fixed: **283 / 351**.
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
