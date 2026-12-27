# Solace-AI MVP program: tracking hub

This folder is the persistent record of the MVP remediation program. The program makes the Solace-AI backend releasable as the confirmed "Pilot + enterprise basics" MVP: a single-host pilot with real users, every message safety-screened, crisis alerts that reach an on-call clinician, encrypted per-user PHI and working deletion, plus backups with a tested restore, MFA, an audit trail and per-environment secrets.

The **method** is in the [master plan](../superpowers/plans/2026-10-18-mvp-remediation.md). **What is decided, what is done and what is still open** lives here.

## Current state

*Edit this section by hand when the phase changes. Last updated 2026-12-27 06:50 UTC. Full handover for a new session: [exec-state/HANDOVER.md](exec-state/HANDOVER.md).*

- **Phase:** W0 to W4 are landed on the session branch `claude/sleepy-bell-1va8qc`. W4 landed as `514cabe` (06:50 UTC), with every finished W5 task. W5 is in its final checks. `main` is `1a720d3` and is untouched; no merge to `main`, no pull request, no deploy; clinical sign-off later.
- **Tracker (set by the controller):** 330 of 334 done. Two in review (WS-01.11 coverage floors; WS-05.19 AWS gate run), one in progress (WS-03.15 removal half), one to do (WS-12.13, owner).
- **W4 barrier:** test round in 3 parts, 0 failed on the landing tree. Final live run 61 of 61. Crisis parts on the landing tree 18 of 18. Dev and strict boot, chat, logs and privacy 134 of 134. Restart proof 15 of 15. Loss check against the branch: 418 files, none deleted, one small loss found and restored (audit row of a refused password change).
- **The W4 patches (`pending/`, including `W4-JOIN-*`) and `wip/W4-TREE-with-fixes.patch.gz` have landed. Never apply them again.**
- **Running:** coverage of all unit suites on `514cabe` (floors for WS-01.11); the bug-finding round over W4 and W5 (`w4-w5-bug-round`); WS-12.F5 closing round 3 (word list increment).
- **Left:** the fixes of the bug round, the coverage floors, the word list increment, one last live pass.
- **Waiting for the owner:** WS-12.13 with the removal half of WS-03.15; X-01 and X-07 (AWS, custodians); X-03; X-05 (named on-call clinicians; blocks go-live); X-06 (legal); X-08.

## Progress

<!-- mvp:summary:start -->

- Tasks done: **330 / 334** (active 3, blocked 0, deferred 0).
- Register entries fixed: **346 / 351**.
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
