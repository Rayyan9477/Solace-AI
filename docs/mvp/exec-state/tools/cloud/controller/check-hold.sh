#!/bin/bash
# check-hold.sh <task> <workflow id> <worktree name> <full head tree> "<until>" "<paths of group 1>" ["<paths of group 2>" ...]
# Compares the lane's files with its head tree, runs every group (each its own pytest process, 4 at once; real-infra
# paths with containers), and holds the task only when all files match and every group passed. KNOWN_RED: an accepted test name.
set -u; T=$1; WF=$2; N=$3; TREE=$4; U=$5; shift 5
S=/tmp/claude-0/s/817651089420/scratchpad/w123; W=/tmp/claude-0/s/817651089420/scratchpad/wt; P=docs/mvp/tools/mvp_docs.py
export L=$W/$N O=/tmp/claude-0/s/817651089420/scratchpad/check-$T ENVIRONMENT=test TELEMETRY_ENABLED=false; mkdir -p $O; rm -f $O/*.log
cd /home/user/Solace-AI; bad=0; base=$(git -C $L rev-parse HEAD)
for f in $(git diff --name-only $base $TREE | grep -v '^docs/mvp'); do
  [ "$(git hash-object $L/$f 2>/dev/null || echo gone)" = "$(git rev-parse -q --verify $TREE:$f || echo gone)" ] || { echo "DIFF $f"; bad=1; }; done
one(){ i=$1; shift; r=""; case "$*" in *tests/realinfra*|*tests/migrations*) r="SOLACE_REQUIRE_REALINFRA=1";; esac
  cd $L; env $r PYTHONPATH="$L:$L/src" .venv/bin/python -m pytest $* -o addopts= -p no:logging -p no:cacheprovider -q --tb=line > $O/$i.log 2>&1; c=$?
  echo "$c $(echo $* | cut -c1-70): $(tail -1 $O/$i.log | sed 's/, [0-9]* warnings.*//')"; }
export -f one; i=0; for g in "$@"; do i=$((i+1)); printf '%s\t%s\n' $i "$g"; done | xargs -P 4 -d '\n' -I{} bash -c 'IFS=$(printf "\t"); set -- $1; unset IFS; one $1 $2' _ {} | tee $O/summary
[ $(wc -l < $O/summary) = $# ] || bad=1
if grep -qv '^0 ' $O/summary; then red=$(grep -hE '^(FAILED|ERROR)' $O/*.log); echo "$red"
  { [ -n "${KNOWN_RED:-}" ] && [ -n "$red" ] && ! echo "$red" | grep -qv "$KNOWN_RED"; } || bad=1; fi
[ $bad = 0 ] || { echo "NOT HELD: $T"; exit 1; }
source $S/hold.sh; git -C $L add migrations services src tests 2>/dev/null; hold $T $WF $N ${TREE:0:7} "$U" "$(sed 's/^[0-9]* //' $O/summary | tr '\n' ';')"
