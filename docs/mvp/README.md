# Solace-AI MVP program: tracking hub

This folder is the persistent record of the MVP remediation program. The program makes the Solace-AI backend releasable as the confirmed "Pilot + enterprise basics" MVP: a single-host pilot with real users, every message safety-screened, crisis alerts that reach an on-call clinician, encrypted per-user PHI and working deletion, plus backups with a tested restore, MFA, an audit trail and per-environment secrets.

The **method** is in the [master plan](../superpowers/plans/2026-10-18-mvp-remediation.md). **What is decided, what is done and what is still open** lives here.

## Current state

*Edit this section by hand when the phase changes. Last updated 2026-12-26 07:56 UTC. Full handover for a new session: [exec-state/HANDOVER.md](exec-state/HANDOVER.md).*

- **Phase:** W1, W2 and W3 are complete on the branch (W3 at `f34d8ec`). Clean-up of W1 to W3 is in progress. HEAD is `8808e0e` (pushed 07:55 UTC). `main` is `1a720d3` and is untouched; no merge to `main` now; clinical sign-off later.
- **Owner order (23:20 UTC, 25 Dec):** clean-up first; then the testing round and the bug round; then W4. No new W4 or W5 lane until the clean-up is landed. ETA: about 21:00 Pakistan time on 26 December, depending on the word list; W4 on 27 December.
- **Bug round (W1 to W3):** all seven important bugs fixed and joined (clinical-2 with WS-15.F3). Joined and tested in `w3bug` (`030df88`): WS-04.F5, WS-13.F8, WS-06.F4, WS-15.F3.
- **Ruling:** a therapy session lives 14 days in the encrypted Redis store instead of 24 hours; the privacy text for users and the clinician must say so.
- **Open:** WS-12.F5 (word list v1.1; fix round 1) and WS-03.F5 (no request lost on idle connections; re-review).
- **Live runs in strict:** first 114 of 115 (one registration got a 502 from the edge; cause open; not seen in three repeats); second on `030df88`: boot 56, chat 29, crisis 14, faults 14 passed so far.
- **Testing round prepared:** `controller/round.sh` and `round.py` (734 test files in 52 groups); `live.sh` records all container logs. It starts when the two open tasks are joined, then the landing on the branch, then W4.
- **Counts (07:56 UTC, from the task rows in TRACKER.md):** 276 of 334 done; 37 held in review; 0 in progress; 21 not started. 198 files in `exec-state/pending/`.
- **W4:** WS-03.17 held and joined into `w4b`.
- **Waiting for the owner:** X-07 (two custodians for the key escrow drill; public age recipients for SOPS); WS-12.13 (deletes about 20 unused files); X-05 (named on-call clinicians; blocks go-live); AWS details and clinician names at the end of W5; clinical sign-off later; X-06 (legal); merge to `main`.

## Progress

<!-- mvp:summary:start -->

- Tasks done: **276 / 334** (active 37, blocked 0, deferred 0).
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
