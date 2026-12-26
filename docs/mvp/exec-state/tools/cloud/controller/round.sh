#!/bin/bash
# round.sh <worktree> [name pattern]: the testing round without the full stack: every test file once, 3 processes at once.
P=/tmp/claude-0/s/817651089420/scratchpad; W=$P/wt/$1; export O=$P/$1-round; mkdir -p $O; [ -n "$NOLOCK" ] || { exec 9> $P/w123/merge.lock; flock 9; }
cd /home/user/Solace-AI; . $W/docs/mvp/exec-state/tools/cloud/images/activate.sh > /dev/null; cd $W || exit 1; git rev-parse HEAD
export PYTHONPATH="$PWD:$PWD/src" ENVIRONMENT=test TELEMETRY_ENABLED=false PYTHONDONTWRITEBYTECODE=1
one(){ IFS=$'\t' read -r n k f <<< "$1"; r=""; [ $k = R ] && r="SOLACE_REQUIRE_REALINFRA=1"; env $r .venv/bin/python -m pytest $f -o addopts= -p no:logging -p no:cacheprovider -q -rfEsxX --timeout 900 > $O/$n.log 2>&1; c=$?
  echo "$c $n: $(tail -1 $O/$n.log)"; grep -E '^(FAILED|ERROR|XPASS)' $O/$n.log | cut -c1-240; }; export -f one
/home/user/Solace-AI/.venv/bin/python $P/w123/round.py $W > $O/groups.tsv || exit 1
grep -E "${2:-.}" $O/groups.tsv | xargs -P ${PAR:-3} -d '\n' -I{} bash -c 'one "$1"' _ {}; echo FINISHED
