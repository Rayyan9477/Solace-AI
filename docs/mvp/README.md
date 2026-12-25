# Solace-AI MVP program: tracking hub

This folder is the persistent record of the MVP remediation program. The program makes the Solace-AI backend releasable as the confirmed "Pilot + enterprise basics" MVP: a single-host pilot with real users, every message safety-screened, crisis alerts that reach an on-call clinician, encrypted per-user PHI and working deletion, plus backups with a tested restore, MFA, an audit trail and per-environment secrets.

The **method** is in the [master plan](../superpowers/plans/2026-10-18-mvp-remediation.md). **What is decided, what is done and what is still open** lives here.

## Current state

*Edit this section by hand when the phase changes. Last updated 2026-12-25 19:40 UTC. Full handover for a new session: [exec-state/HANDOVER.md](exec-state/HANDOVER.md).*

- **Phase:** W0 to W3 are done and on the branch `claude/sleepy-bell-1va8qc` (landing `8e17f4d`, 15:28 UTC). The last save is `45f1e23` (19:32 UTC); the next is at 20:33 UTC. `main` is `1a720d3` and is untouched; merging to `main` and pull requests stay with the owner.
- **Open W3 point, the audit rows:** the W3 exit criterion "every PHI access has a row" was not met at the barrier: 13 routes or cases in a sweep of 148, plus a 14th found later (`POST /users/account-setup`), now closed. WS-13.F5 and WS-11.F4 are built, reviewed and merged in `w3aud`. Strict live run of `w3aud`: boot and secrets 56, chat 28, crisis 6 passed; faults still running. Left: the last round of WS-11.F4, its merge, the chat part live again, the landing.
- **Counts (19:33 UTC, from the task rows in TRACKER.md):** 276 of 334 done (W0 65, W1 70, W2 77, W3 64); 25 held in review; 6 in progress; 27 not started. 184 files in `exec-state/pending/`.
- **W4 (worktree `w4b`):** WS-07.9, WS-07.10 with WS-08.19, WS-03.13, WS-04.12 and WS-16.15 with WS-16.18 are held and joined. WS-12.15 is in its hold check. Seven `W4-JOIN-*` patches land with W4. The first strict live run of `w4b`: crisis 6, faults 14, chat 19 of 21, boot 55 of 60; the 7 failures were test faults and are corrected; boot and chat run again.
- **Running:** WS-12.F4, WS-03.10, WS-04.13, WS-15.19 with WS-15.21, WS-18.16. **Next:** WS-04.14, WS-05.17, WS-17.15, WS-16.19 with WS-16.20, WS-03.12, WS-06.13.
- **Before staging:** the `AUDIT_HMAC_KEY` rotation procedure in `docs/runbooks/secrets.md` (hand-off, after WS-03.10).
- **Container restart at 17:31 UTC:** nothing lost. After a restart: `service docker start`, then `echo 262144 > /sys/fs/cgroup/cpu/docker/cpu.shares`.
- **Waiting for the owner (other work continues):** WS-12.13 (deletes about 20 unused files); X-05 (named on-call clinicians; blocks go-live); AWS details and clinician names at the end of W5; X-06 (legal); X-07 (public age recipients for SOPS, now due); merge to `main`.
- **Owner gates:** X-15 and X-04 come after the controlled launch.

## Progress

<!-- mvp:summary:start -->

- Tasks done: **276 / 334** (active 33, blocked 0, deferred 0).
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
