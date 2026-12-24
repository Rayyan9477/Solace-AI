#!/bin/bash
# light-hold.sh <task> <workflow id> <worktree name> <full head tree> "<until>" [more test paths ...]
# The hold check when the lane itself ran its full suites on this very tree: every test file that the task changed or
# added, plus the shared gates. The full suites run again on the joined code before landing (Ruling of 2026-12-24 09:10).
S=/tmp/claude-0/s/817651089420/scratchpad/w123; L=/tmp/claude-0/s/817651089420/scratchpad/wt/$3
T=$(git -C $L diff --name-only --diff-filter=AM $(git -C $L rev-parse HEAD) $4 | grep -E '(^|/)test_[^/]*\.py$' | grep -v '^tests/e2e/')
r=$(echo "$T" | grep '^tests/realinfra')
a=(); while read -r d; do u=$(echo "$T" | grep "^$d/" | grep -v '^tests/realinfra' | tr '\n' ' '); [ -n "${u// }" ] && a+=("$u"); done < <(echo "$T" | cut -d/ -f1,2 | sort -u)  # one process per service or tests folder
for f in $r; do a+=("$f"); done
g="tests/contracts tests/bootstrap/test_service_conformance.py tests/build/test_mvp_038_lint_gate.py tests/build/test_import_roots.py"
echo "groups: ${#a[@]} from the task, then the gates and: ${*:6}"
exec flock $S/hold.lock $S/check-hold.sh "$1" "$2" "$3" "$4" "$5" "${a[@]}" "$g" "${@:6}"
