# Solace-AI MVP program: tracking hub

This folder is the persistent record of the MVP remediation program. The program makes the Solace-AI backend releasable as the confirmed "Pilot + enterprise basics" MVP: a single-host pilot with real users, every message safety-screened, crisis alerts that reach an on-call clinician, encrypted per-user PHI and working deletion, plus backups with a tested restore, MFA, an audit trail and per-environment secrets.

The **method** is in the [master plan](../superpowers/plans/2026-10-18-mvp-remediation.md). **What is decided, what is done and what is still open** lives here.

## Current state

*Edit this section by hand when the phase changes. Last updated 2027-01-01 06:21 UTC. Full handover for a new session: [exec-state/HANDOVER.md](exec-state/HANDOVER.md); its first block is the newest state.*

- **Phase:** W0 to W5 are on the branch `claude/sleepy-bell-1va8qc`. WS-12.13 (unused code, settings and packages deleted on the owner's word of 2026-12-31) and the removal half of WS-03.15 are done, and so is WS-13.F13 (the alert page keeps the clinician's answer); both land with the commit of 07:21 UTC. No lane is unfinished. `main` is `1a720d3` and is untouched. No pull request, no AWS run, no clinical sign-off for now.
- **Tests:** unit suites 55,011 passed, coverage 89.4 and every floor; every container group passed, with one red in both runs, `test_mvp_008 [.venv/x]` (a worktree's link). Live strict: crisis 31, journeys 114, phrase recall 1, restart, logs and autoheal 4, all passed. Live dev: crisis 31, journeys 82, phrase recall 1, restart, logs and autoheal 3; the power cut failed there on its first run ever and now runs in strict only (ruling in the ledger). `tests/clinical/test_screen_text_properties.py` is not run in this round.
- **Release-gate rehearsal (finished, not passed):** two runs on `a9cbaa4`, 13 hours; one failure in both runs, a fault in that test (fixed in `fff8a3e`). The tool said "REHEARSAL NOT ok". No rehearsal has said "ok"; the gate is not recorded as passed.
- **Release:** the new user-service image goes together with the new compose files and the secrets file without the three Fernet names. No rollback to a release from before WS-12.13 (`docs/runbooks/deploy.md`).
- **Left for the owner:** pull request ("Not yet"); WS-05.19 on AWS ("Later"; X-01, X-07); X-05 on-call clinicians ("Still looking"; needed before launch); X-06. After the launch: X-15 and X-04.

## Progress

<!-- mvp:summary:start -->

- Tasks done: **336 / 337** (active 1, blocked 0, deferred 0).
- Register entries fixed: **350 / 351**.
- Per-wave and per-workstream counts: [TRACKER.md](TRACKER.md).

<!-- mvp:summary:end -->

## Documents

| File | Holds | Updated by | When |
|---|---|---|---|
| [DECISIONS.md](DECISIONS.md) | All 31 owner decisions: the answer, the original recommendation, the tasks gated on it, the plan impact, and sign-off fields | the owner and the controller | when a decision or sign-off changes |
| [TRACKER.md](TRACKER.md) | One row per task with its Status, grouped by wave and phase; the barrier log | the controller (via `tools/mvp_docs.py`) | when a task changes state; at each barrier |
| [OPEN-ITEMS.md](OPEN-ITEMS.md) | Owner actions (X-xx), sign-offs and risks (R-xx) | the owner and the controller | when an item changes |
| [LOG.md](LOG.md) | Dated history: decisions, plan changes, barriers | the controller | at every notable event |
| [../MVP-ISSUE-REGISTER.md](../MVP-ISSUE-REGISTER.md) | The binding issue list (362 entries); its status column is derived from TRACKER.md | `tools/mvp_docs.py` | with every command that changes a task |
| [Master plan](../superpowers/plans/2026-10-18-mvp-remediation.md) | Scope, decisions snapshot, waves, execution protocol, risks | re-rendered from the plan sources | when the plans change |
| [Workstream plans](../superpowers/plans/2026-10-18-mvp-remediation/) | The 18 plans with every task's failing test, files and interfaces | planners | when a task changes |

## How to update

- **A task changes state:** `python docs/mvp/tools/mvp_docs.py set WS-NN.K <status> --note "<tree id or reason>"`. The statuses are `todo`, `in-progress`, `review`, `fixing`, `done`, `blocked` and `deferred`. The command recounts this page and the tracker.
- **A wave barrier passes:**
  1. Fill the row in TRACKER.md's barrier log: tree id, zip, test counts, register delta.
  2. Add a LOG.md entry.
  3. Check the register: `mvp_docs.py check` says whether it is up to date, and `mvp_docs.py register` renders it.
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
