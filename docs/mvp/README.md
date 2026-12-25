# Solace-AI MVP program: tracking hub

This folder is the persistent record of the MVP remediation program. The program makes the Solace-AI backend releasable as the confirmed "Pilot + enterprise basics" MVP: a single-host pilot with real users, every message safety-screened, crisis alerts that reach an on-call clinician, encrypted per-user PHI and working deletion, plus backups with a tested restore, MFA, an audit trail and per-environment secrets.

The **method** is in the [master plan](../superpowers/plans/2026-10-18-mvp-remediation.md). **What is decided, what is done and what is still open** lives here.

## Current state

*Edit this section by hand when the phase changes. Last updated 2026-12-25 23:20 UTC. Full handover for a new session: [exec-state/HANDOVER.md](exec-state/HANDOVER.md).*

- **Phase:** W1, W2 and W3 are complete on the branch (W3 at `f34d8ec`, identical to the tested tree). `main` is `1a720d3` and is untouched; no merge to `main` now, and clinical sign-off comes later.
- **Owner order (23:20 UTC):** the audit fixes and follow-ups of W1 to W3 first; then a testing round and a bug-finding round on W1 to W3; then W4. No new W4 or W5 lane starts until then.
- **Counts (23:14 UTC, from the task rows in TRACKER.md):** 276 of 334 done (W0 65, W1 70, W2 77, W3 64); 30 held in review; 7 in progress; 21 not started. 191 files in `exec-state/pending/`.
- **Last save on GitHub:** `d9b1df7` (22:36 UTC); next 23:38 UTC.
- **WS-04.F4 (done):** Alertmanager did not restart after a container restart, so no alert mail after a crash or reboot; fixed test first; goes out with the 23:38 UTC save and is in `w4b`.
- **Follow-up tree `w3fu`:** WS-06.F3, WS-15.F2 (formerly WS-15.F1), WS-13.F4, WS-12.F5 (word list v1.1), WS-12.F4 (faster start) land on the branch; WS-13.F6 (audit minor findings) is in review.
- **Bug-finding round:** `wf_23990543-f52` (read only, `w3fu`). Then the testing round: full regression, all of `tests/e2e` in strict, a restart of every container.
- **Still running:** WS-04.13, WS-03.12, WS-03.11, WS-03.17, WS-13.17, WS-16.20. WS-05.17 is reviewed clean; its hold check is later.
- **Waiting for the owner (other work continues):** X-07 (two custodians for the key escrow drill; public age recipients for SOPS); WS-12.13 (deletes about 20 unused files); X-05 (named on-call clinicians; blocks go-live); AWS details and clinician names at the end of W5; clinical sign-off later; X-06 (legal); merge to `main`.
- **Container restart at 17:31 UTC:** nothing lost. After a restart: `service docker start`, then `echo 262144 > /sys/fs/cgroup/cpu/docker/cpu.shares`.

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
