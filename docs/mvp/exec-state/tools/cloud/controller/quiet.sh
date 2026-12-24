#!/bin/bash
# quiet.sh <worktree> <log dir> <test file>...: runs each file alone, one after the other, when the 1-minute load is under 16
# (or after 20 minutes of waiting), with containers and first in line. Prints one line per file; exit 1 when one is red.
L=/tmp/claude-0/s/817651089420/scratchpad/wt/$1; O=$2; shift 2; mkdir -p $O; bad=0; cd $L
exec 9>/tmp/claude-0/s/817651089420/scratchpad/w123/hold.lock; flock 9
for f in "$@"; do ok=1; for n in 1 2 3; do for i in $(seq 1 80); do awk '{exit !($1<16)}' /proc/loadavg && break; sleep 15; done
    SOLACE_REQUIRE_REALINFRA=1 ENVIRONMENT=test TELEMETRY_ENABLED=false PYTHONPATH="$L:$L/src" setsid bash -c 'echo -12 > /proc/self/autogroup 2>/dev/null; exec .venv/bin/python -m pytest '"$f"' -o addopts= -p no:logging -p no:cacheprovider -q --tb=short' > $O/$(basename $f).$n.log 2>&1 9>&-; ok=$?
    echo "$ok try $n $f: $(tail -1 $O/$(basename $f).$n.log)"; [ $ok = 0 ] && break; done; [ $ok = 0 ] || bad=1; done; exit $bad
