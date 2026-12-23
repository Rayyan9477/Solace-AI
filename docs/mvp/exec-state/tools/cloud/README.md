# Cloud lane tools

What the controller used from 2026-12-22 to run several W1 tasks at once in a cloud session. The controller alone writes to git.

| File | Use |
|---|---|
| `task-lane.js` | Workflow script for one task: implement, two review lenses, skeptics, up to three fix rounds. Args: `task`, `model`, `docker`, `root` (the lane's worktree), `suites`, `lens`, `notes`, `scratch`. |
| `lane-tree.sh <name>` | Makes the lane's worktree of HEAD under `$SOLACE_LANES`, with a link to `.venv`. |
| `lane.py <workflow task id>` | Prints what a finished lane reports. Reads `$SOLACE_TASKS/<id>.output`. |
| `land.sh <task> <head tree> <worktree> "<suites>" <files>` | Copies the lane's files into the main checkout, re-runs the suites (at most four pytest processes) and stages the files. It refuses when a file changed since the lane started. Never edit it while it runs. |
| `record.py <task> <id> "<tests>" ["<how the controller closed what was open>"]` | Ledger lines, hand-offs and the tracker row. Read the diff before you commit: a later fix round can replace an earlier ruling. |
| `images/` | Builds the service images inside the VM, where two hosts of the Dockerfiles are refused. Source `images/activate.sh` in the same command as each build or compose run. For local tests only: never push these images. |

Rules that held up: one full stack at a time (`flock`), at most four lanes with containers, a file that two lanes need goes to the second lane after the first has landed, and an existing test that a required change breaks belongs to that task.
