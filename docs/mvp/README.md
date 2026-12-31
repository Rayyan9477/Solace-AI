# Solace-AI MVP program: tracking hub

This folder is the persistent record of the MVP remediation program. The program makes the Solace-AI backend releasable as the confirmed "Pilot + enterprise basics" MVP: a single-host pilot with real users, every message safety-screened, crisis alerts that reach an on-call clinician, encrypted per-user PHI and working deletion, plus backups with a tested restore, MFA, an audit trail and per-environment secrets.

The **method** is in the [master plan](../superpowers/plans/2026-10-18-mvp-remediation.md). **What is decided, what is done and what is still open** lives here.

## Current state

*Edit this section by hand when the phase changes. Last updated 2026-12-31 02:45 UTC. Full handover for a new session: [exec-state/HANDOVER.md](exec-state/HANDOVER.md); its first block is the newest state.*

- **Phase:** W0 to W5 are on the branch `claude/sleepy-bell-1va8qc` (at `d105c7c`, 01:28 UTC). The last lane, WS-12.F8 (ages in the crisis word list), is finished; it lands as one increment, commit `WS-12.F8 and the release-gate fixes` (tree `56ee923` of `w4fix`) (about 02:45 UTC), with the six release-gate fixes and the rate-limit fix `8030752`. `main` is `1a720d3` and is untouched. No pull request, no AWS run, no clinical sign-off for now.
- **Checks on the joined tree:** clinical 5,789 (green); safety, orchestrator screen, diagnosis screen, notification, memory, solace_security, solace_testing, scripts, bootstrap and release gate all green; `tests/build` green except a known worktree-only case. Live crisis parts: strict 31 of 31, dev 31 of 31; phrase recall strict passed.
- **Next:** a complete two-run rehearsal of the release gate on `WS-12.F8 and the release-gate fixes` (tree `56ee923` of `w4fix`) (about 9 to 11 hours); then `TIMEOUT_HOURS` if needed; clean-up; the final word to the owner.
- **Follow-ups (not part of the program):** digits in a hyphenated age; a child online who writes the age with an article; an age with a half; two ages that share a unit; an age after the word for the person.
- **Owner only:** WS-05.19 (AWS; X-01, X-07); WS-12.13 and the removal half of WS-03.15; X-05; X-06; X-15 and X-04 after the launch.

## Progress

<!-- mvp:summary:start -->

- Tasks done: **334 / 337** (active 2, blocked 0, deferred 0).
- Register entries fixed: **347 / 351**.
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
