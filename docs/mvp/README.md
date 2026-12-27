# Solace-AI MVP program: tracking hub

This folder is the persistent record of the MVP remediation program. The program makes the Solace-AI backend releasable as the confirmed "Pilot + enterprise basics" MVP: a single-host pilot with real users, every message safety-screened, crisis alerts that reach an on-call clinician, encrypted per-user PHI and working deletion, plus backups with a tested restore, MFA, an audit trail and per-environment secrets.

The **method** is in the [master plan](../superpowers/plans/2026-10-18-mvp-remediation.md). **What is decided, what is done and what is still open** lives here.

## Current state

*Edit this section by hand when the phase changes. Last updated 2026-12-27 11:44 UTC. Full handover for a new session: [exec-state/HANDOVER.md](exec-state/HANDOVER.md).*

- **Phase:** W0 to W4 are landed on the session branch (W4 as `514cabe`, 06:50 UTC). The W5 work is in the joined tree `w4fix` and is not landed yet. HEAD is `ada9683` (10:57 UTC); the next save is due at 11:59 UTC. `main` is `1a720d3` and is untouched; no merge to `main`, no pull request, no deploy; clinical sign-off later.
- **Tracker (set by the controller):** 330 of 334 done; 2 in review (WS-01.11 coverage floors; WS-05.19 AWS gate run); 1 in progress (WS-03.15 removal half); 1 to do (WS-12.13, owner).
- **Joined in `w4fix`:** WS-18.F2; the coverage floors of WS-01.11; the WS-12.F5 closing increment (31,899 tests of the word list groups passed); WS-13.F9 (3,244 merge tests passed); WS-03.F7 (merge tests running, 3,604 passed so far, none failed).
- **Restore and rollback (WS-03.F7):** clean after three fix rounds. Not yet rehearsed on a host.
- **Live run:** the first half of the last strict run (tree `60fbbfe`, before WS-03.F7, WS-08.F4 and WS-15.F5) passed 35 of 35. The rest runs on the final tree.
- **Running:** WS-15.F5 (therapy after a crisis; second fix round); WS-08.F4 (external logins at an account takeover; the restore script's timelines).
- **Left of W5:** join WS-15.F5 and WS-08.F4; the second half of the live run; coverage against the floors; the loss check; the landing in one commit. Expected late evening Pakistan time on 27 December.
- **Waiting for the owner:** WS-12.13 and the removal half of WS-03.15; X-01 and X-07 (AWS, custodians; WS-05.19 waits for them); X-03; X-05 (blocks go-live); X-06 (legal); X-08.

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
