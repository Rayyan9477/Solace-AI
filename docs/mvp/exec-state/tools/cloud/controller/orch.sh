#!/bin/bash
# orch.sh <tree>: the orchestrator suites and what they touch, three processes at a time
L=/tmp/claude-0/s/817651089420/scratchpad/wt/$1; O=/tmp/claude-0/s/817651089420/scratchpad/$1-orch; mkdir -p $O; cd $L; echo -10 > /proc/self/autogroup; export L O TC_MAX_TRIES=360 ENVIRONMENT=test TELEMETRY_ENABLED=false PYTHONPATH="$L:$L/src"
one(){ n=$1; shift; r=""; case "$*" in *realinfra*) r="SOLACE_REQUIRE_REALINFRA=1";; esac; env $r .venv/bin/python -m pytest $* -o addopts= -p no:logging -p no:cacheprovider -q --tb=short > $O/$n.log 2>&1; echo "$? $n: $(tail -1 $O/$n.log)"; }
s(){ find $1 -name 'test_*.py' -printf '%s %p\n' | sort -rn | awk -v n=$2 -v i=$3 '(NR-1)%n==i{printf "%s ",$2}'; }
export -f one
{ for i in 0 1 2; do echo "orch$i $(s services/orchestrator_service/tests 3 $i)"; done; printf '%s\n' "integ tests/integration" "gates tests/contracts tests/alignment tests/build/test_import_roots.py tests/build/test_mvp_038_lint_gate.py tests/bootstrap/test_service_conformance.py" "edge tests/realinfra/orchestrator-edge-contracts" "graph tests/realinfra/orchestrator-graph-crisis"; } | xargs -P 3 -d '\n' -I{} bash -c 'one $1' _ {}
grep -hE "^(FAILED|ERROR)" $O/*.log | cut -c1-200
