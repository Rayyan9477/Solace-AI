# Solace-AI MVP program: tracking hub

This folder is the persistent record of the MVP remediation program. The program makes the Solace-AI backend releasable as the confirmed "Pilot + enterprise basics" MVP: a single-host pilot with real users, every message safety-screened, crisis alerts that reach an on-call clinician, encrypted per-user PHI and working deletion, plus backups with a tested restore, MFA, an audit trail and per-environment secrets.

The **method** is in the [master plan](../superpowers/plans/2026-10-18-mvp-remediation.md). **What is decided, what is done and what is still open** lives here.

## Current state

*Edit this section by hand when the phase changes. Last updated 2026-12-24 12:15 UTC. Full handover for a new session: [exec-state/HANDOVER.md](exec-state/HANDOVER.md).*

- **Phase:** W0 passed (barrier tree `fe7022d`, 2026-11-24). W1 is open: 49 of 69 tasks are done (without the F tasks), and WS-12.3 (crisis lexicon v1) is in its last part and closing batch. No W1 chat task is on the branch yet: they are held patches. W2 is 1 of 77 and W3 is 0 of 64; both are being built and held. Work is on branch `claude/sleepy-bell-1va8qc` (HEAD `955450f`, pushed). `main` is `1a720d3` and is untouched.
- **Counts (12:15 UTC, from the task rows in TRACKER.md):** 117 of 334 done (W1 50 of 69 without the F tasks); 104 built and reviewed and held in `exec-state/pending/`; 15 in progress; 98 not started.
- **Decided today (owner, 2026-12-23):**
  - The provisional crisis values are accepted for building (gate R-33 open).
  - Clinician sign-off (X-15, X-04) comes after a controlled launch.
  - D13: the shared revocation check fails open on a Redis error for access and service tokens, and refuses refresh and API-key tokens.
  - Target: W1 to W3 engineering by 2026-12-25 19:00 UTC, with quality first.
- **Held since 11:07:** WS-04.11 and WS-17.13 (W3); WS-17.13 keeps users' words out of the memory service's logs. **Reviewed, check running:** WS-14.17. **Live rehearsal of the joined W1 code is complete:** dev 68 passed, 1 xfailed; strict production 77 passed, 1 xfailed, and one start limit missed under load (fixed by the CPU weight 262144). The final word list runs all steps again. **Owner go-ahead (about 12:09 UTC):** finish the word list, land W1 on the working branch, then W2 and W3; merge to `main` and the pull request stay with the owner. **WS-12.3:** part D's second fix round and E1, E2 are in progress. **Running:** WS-11.7, WS-15.9, WS-16.6, WS-14.18 and WS-14.20, WS-06.12, WS-12.12, WS-08.11 and WS-08.12, WS-05.14, WS-14.19 and WS-14.22, WS-17.14. New: WS-12.F4 (after W3). Unfinished work is saved as patches in `exec-state/wip/`.
- **Next:** join WS-12.3 part D (second fix round) with E1 and E2 and land it; land the safety chain 12.6 to 12.11, WS-16.F2, WS-13.F3 and WS-12.6; then the W1 chat stack (WS-10.2 to 10.8, 11.4, 11.5, 11.2 and 11.3, WS-11.3 last; WS-10.16 with them); then the live checks on the final word list (dev, then strict); then WS-12.F3 and WS-05.F2 (last); then the W1 barrier, run here. Order and migration-slot rules: [HANDOVER section 4](exec-state/HANDOVER.md).
- **Owner actions open:** X-05 (named on-call clinicians; blocks go-live), X-07 (public age keys by the end of W3), X-14 (cloud egress host), X-01, X-03, X-06, X-08 and X-09. See [OPEN-ITEMS.md](OPEN-ITEMS.md).

## Progress

<!-- mvp:summary:start -->

- Tasks done: **117 / 334** (active 119, blocked 0, deferred 0).
- Register entries fixed: **110 / 351**.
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
