#!/bin/bash
# qmerge.sh <worktree of the lane> <head tree> <task> <group>...: one after the other (merge.lock): apply the lane's diff to
# w3bug, compare each file with the reviewed one, commit, run the groups ("R:" in front: with real infrastructure), 3 at once.
P=/tmp/claude-0/s/817651089420/scratchpad; W=$P/wt/w3bug; L=$1; T=$2; K=$3; shift 3; exec 9> $P/w123/merge.lock; flock 9; cd /home/user/Solace-AI
git diff --binary $(git -C $P/wt/$L rev-parse HEAD) $T -- . ':!docs/mvp' > $P/d/$K.patch
git -C $W apply --3way --index $P/d/$K.patch > $P/d/$K.log 2>&1 || { echo "CONFLICT $K"; grep -iE "conflict|error" $P/d/$K.log; git -C $W diff --name-only --diff-filter=U; exit 1; }
for f in $(git apply --numstat $P/d/$K.patch | cut -f3); do [ "$(git -C $W rev-parse -q --verify :$f)" = "$(git rev-parse -q --verify $T:$f)" ] || echo "joined with other changes: $f"; done
git -C $W commit -qm "$K (clean)"; echo "merged $K $(git -C $W rev-parse --short HEAD)"; cp $P/wt/$L/docs/mvp/exec-state/reports/$K-report.md docs/mvp/exec-state/reports/
cd $W; [ -n "$(printf "%s\n" "$@" | grep "^R:")" ] && . /home/user/Solace-AI/docs/mvp/exec-state/tools/cloud/images/activate.sh > /dev/null; cd $W; export O=$P/w3bug-out PYTHONPATH="$PWD:$PWD/src" ENVIRONMENT=test TELEMETRY_ENABLED=false PYTHONDONTWRITEBYTECODE=1
one(){ n=$1; g=$2; r=""; case "$g" in R:*) r="SOLACE_REQUIRE_REALINFRA=1"; g=${g#R:};; esac; env $r .venv/bin/python -m pytest $g -o addopts= -p no:logging -p no:cacheprovider -q --timeout 900 > $O/$n.log 2>&1; c=$?; echo "$c $n $(echo $g | cut -c1-60): $(tail -1 $O/$n.log)"; grep -E '^(FAILED|ERROR)' $O/$n.log | cut -c1-220; }; export -f one
i=0; for g in "$@"; do i=$((i+1)); printf '%s\t%s\n' "$K-$i" "$g"; done | xargs -P 3 -d '\n' -I{} bash -c 'n=${1%%	*}; g=${1#*	}; one "$n" "$g"' _ {}; echo FINISHED
