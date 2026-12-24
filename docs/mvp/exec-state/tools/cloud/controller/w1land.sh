#!/bin/bash
# w1land.sh: the suites that the W1 landing touches, on the rehearsal worktree, two processes at a time, first run only
L=/tmp/claude-0/s/817651089420/scratchpad/wt/w1land; O=/tmp/claude-0/s/817651089420/scratchpad/w1land; mkdir -p $O; cd $L
exec 9>/tmp/claude-0/s/817651089420/scratchpad/w123/hold.lock; flock 9
export L O; one(){ n=$1; shift; r=""; case "$*" in *realinfra*) r="SOLACE_REQUIRE_REALINFRA=1";; esac; env $r ENVIRONMENT=test TELEMETRY_ENABLED=false PYTHONPATH="$L:$L/src" .venv/bin/python -m pytest $* -o addopts= -p no:logging -p no:cacheprovider -q --tb=short > $O/$n.log 2>&1 9>&-; echo "$? $*: $(tail -1 $O/$n.log)"; }
export -f one
printf '%s\n' "safety services/safety_service/tests" "orch services/orchestrator_service/tests" "diag services/diagnosis_service/tests" "integ tests/integration" "small tests/contracts tests/alignment tests/build/test_import_roots.py tests/build/test_mvp_038_lint_gate.py tests/test_syntax_and_imports.py" "boot tests/bootstrap" "rsafe tests/realinfra/safety-detection-lexicon" | xargs -P 2 -d '\n' -I{} bash -c 'one $1' _ {}
grep -hE "^(FAILED|ERROR)" $O/*.log | sort -u > $O/red; wc -l < $O/red
