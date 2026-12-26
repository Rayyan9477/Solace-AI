#!/bin/bash
# live.sh <worktree> <dev|strict|staging> <name>:<pytest args>...: the full stack, one part after the other, under the stack lock.
# Logs in scratchpad/<worktree>-live. Each part builds what changed, starts its own stack and removes it.
P=/tmp/claude-0/s/817651089420/scratchpad; W=$1; PR=$2; shift 2; L=$P/$W-live; mkdir -p $L; cd $P/wt/$W || exit 1
exec 9>$P/w123/stack.lock; flock 9
$P/w123/follow.sh $L/containers 9>&- & F=$!; trap "kill $F 2>/dev/null" EXIT  # keeps every container log of the stack
echo -12 > /proc/self/autogroup; . docs/mvp/exec-state/tools/cloud/images/activate.sh || exit 1
export PYTHONPATH="$PWD:$PWD/src" ENVIRONMENT=test TELEMETRY_ENABLED=false SOLACE_BARRIER_WAVE=${BARRIER:-1}
case $PR in dev) export SOLACE_E2E_PROFILE=dev SOLACE_E2E_ENVIRONMENT=development;; strict) export SOLACE_E2E_PROFILE=strict SOLACE_E2E_ENVIRONMENT=production;; staging) export SOLACE_E2E_PROFILE=strict SOLACE_E2E_ENVIRONMENT=staging;; esac
for part in "$@"; do n=${part%%:*}; echo "$(date -u +%H:%M) start $PR-$n"
  .venv/bin/python -m pytest ${part#*:} -o addopts= -p no:logging -p no:cacheprovider -q -s -rfExX > $L/$PR-$n.log 2>&1; c=$?; echo "$(date -u +%H:%M) $c $PR-$n: $(tail -1 $L/$PR-$n.log)"; grep -E '^(FAILED|ERROR|XPASS|XFAIL)' $L/$PR-$n.log | cut -c1-260; done
grep -l e2e_login_rate_limited $L/$PR-*.log; docker ps -a --format '{{.Names}}' | grep solace-e2e-; docker volume ls -q | grep solace-e2e-
exit 0
