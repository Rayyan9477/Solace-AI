#!/bin/bash
# w2final.sh: every suite on a joined tree (all services), three processes at a time; reds are run again alone by hand
L=/tmp/claude-0/s/817651089420/scratchpad/wt/${1:?tree}; O=/tmp/claude-0/s/817651089420/scratchpad/$1-out; mkdir -p $O; cd $L; echo -9 > /proc/self/autogroup
source /home/user/Solace-AI/docs/mvp/exec-state/tools/cloud/images/activate.sh > /dev/null
export L O TC_MAX_TRIES=360; one(){ n=$1; shift; r=""; case "$*" in *realinfra*|*tests/deploy*|*migrations*|*bootstrap*) r="SOLACE_REQUIRE_REALINFRA=1";; esac; env $r ENVIRONMENT=test TELEMETRY_ENABLED=false PYTHONPATH="$L:$L/src" .venv/bin/python -m pytest $* -o addopts= -p no:logging -p no:cacheprovider -q --tb=short > $O/$n.log 2>&1; echo "$? $n: $(tail -1 $O/$n.log)"; }
s(){ find $1 -name 'test_*.py' -printf '%s %p\n' | sort -rn | awk -v n=$2 -v i=$3 '(NR-1)%n==i{printf "%s ",$2}'; }
export -f one
{ for i in 0 1 2; do echo "orch$i $(s services/orchestrator_service/tests 3 $i)"; done; for i in 0 1 2; do echo "sec$i $(s tests/solace_security 3 $i)"; done; for i in 0 1; do echo "safety$i $(s services/safety_service/tests 2 $i)"; done
printf '%s\n' "diag services/diagnosis_service/tests" "notif services/notification-service/tests" "pers services/personality_service/tests" "analytics services/analytics-service/tests" "config tests/config_service" "common tests/solace_common" "secsys tests/security tests/system" "therapy services/therapy_service/tests" "user services/user-service/tests" "memory services/memory_service/tests" "integ tests/integration" \
 "small tests/contracts tests/alignment tests/build tests/test_syntax_and_imports.py tests/scripts" "clin tests/clinical --ignore=tests/clinical/test_screen_text_properties.py" "boot tests/bootstrap" "testing tests/solace_testing" "events tests/solace_events" "infra tests/solace_infrastructure" "deploy tests/deploy" "migr tests/migrations"
for d in $(ls -d tests/realinfra/*/); do echo "ri-$(basename $d) $d"; done; } | xargs -P 3 -d '\n' -I{} bash -c 'one $1' _ {} | tee $O/summary
grep -hE "^(FAILED|ERROR)" $O/*.log | sort -u > $O/red; echo "red: $(wc -l < $O/red)"; cut -c1-200 $O/red | head -60
