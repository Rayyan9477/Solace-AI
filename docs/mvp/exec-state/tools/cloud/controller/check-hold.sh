#!/bin/bash
# check-hold.sh <task> <workflow id> <worktree name> <full head tree> "<until>" "<paths of group 1>" ["<paths of group 2>" ...]
# Compares the lane's files with its head tree, runs every group (each its own pytest process, 4 at once; real-infra
# paths with containers), and holds the task only when all files match and every group passed. KNOWN_RED: an accepted test name.
set -u; T=$1; WF=$2; N=$3; TREE=$4; U=$5; shift 5
S=/tmp/claude-0/s/817651089420/scratchpad/w123; W=/tmp/claude-0/s/817651089420/scratchpad/wt; P=docs/mvp/tools/mvp_docs.py
export TC_MAX_TRIES=360 L=$W/$N O=/tmp/claude-0/s/817651089420/scratchpad/check-$T ENVIRONMENT=test TELEMETRY_ENABLED=false; mkdir -p $O; rm -f $O/*.log $O/notes $O/red
cd /home/user/Solace-AI; bad=0; base=$(git -C $L rev-parse HEAD)
for f in $(git diff --name-only $base $TREE | grep -v '^docs/mvp'); do
  [ "$(git hash-object $L/$f 2>/dev/null || echo gone)" = "$(git rev-parse -q --verify $TREE:$f || echo gone)" ] || { echo "DIFF $f"; bad=1; }; done
one(){ i=$1; shift; r=""; case "$*" in *tests/bootstrap*|*tests/realinfra*|*tests/migrations*|*tests/deploy*|*test_mvp_036_alert*) r="SOLACE_REQUIRE_REALINFRA=1";; esac
  cd $L; env $r PYTHONPATH="$L:$L/src" .venv/bin/python -m pytest $* -o addopts= -p no:logging -p no:cacheprovider -q --tb=line > $O/$i.log 2>&1; c=$?
  echo "$c $(echo $* | cut -c1-70): $(tail -1 $O/$i.log | sed 's/, [0-9]* warnings.*//')"; }
# tests/deploy builds images: in the cloud VM that needs the build shim.
case "$*" in *tests/deploy*) source $L/docs/mvp/exec-state/tools/cloud/images/activate.sh >/dev/null;; esac
export -f one; i=0; for g in "$@"; do i=$((i+1)); printf '%s\t%s\n' $i "$g"; done | xargs -P 4 -d '\n' -I{} bash -c 'IFS=$(printf "\t"); set -- $1; unset IFS; one $1 $2' _ {} | tee $O/summary
[ $(wc -l < $O/summary) = $# ] || bad=1
# A file with a red case (KNOWN_RED apart) runs again whole and alone, first in line for the processor; it must pass twice.
again(){ (cd $L; r=""; case "$1" in tests/realinfra*|tests/migrations*|tests/deploy*|*test_mvp_036_alert*) r="SOLACE_REQUIRE_REALINFRA=1";; esac
  env $r PYTHONPATH="$L:$L/src" setsid bash -c 'echo -10 > /proc/self/autogroup 2>/dev/null; exec .venv/bin/python -m pytest '"$1"' -o addopts= -p no:logging -p no:cacheprovider -q --tb=short' > $O/again-$2.log 2>&1); }
# A group that stopped while it was loading ran nothing: repeating the named files is not enough.
grep -lE 'Interrupted: |no tests ran|^INTERNALERROR|KeyboardInterrupt' $O/[0-9]*.log && { echo "a group did not run to its end"; bad=1; }
if grep -qv '^0 ' $O/summary; then
  grep -hE '^(FAILED|ERROR)' $O/[0-9]*.log | sort -u > $O/red
  [ -s $O/red ] || { echo "a group failed without a named case"; bad=1; }
  open=$(grep -v "${KNOWN_RED:-^$}" $O/red); echo "$open"
  for f in $(echo "$open" | sed -E 's/^(FAILED|ERROR) //; s/::.*//; s/ - .*//' | sort -u); do
    [ -f "$L/$f" ] || { echo "cannot repeat $f"; bad=1; continue; }
    for n in 1 2; do again $f $n; c=$?; line="$(tail -1 $O/again-$n.log)"; echo "again $n, alone: $f: $c $line"
      if [ $c = 0 ]; then echo "0 repeated alone, $f: $line" >> $O/notes; else grep -hE '^(FAILED|ERROR)' $O/again-$n.log | grep -v "${KNOWN_RED:-^$}" && bad=1; grep -qE '^(FAILED|ERROR)' $O/again-$n.log || bad=1; fi; done; done; fi
[ $bad = 0 ] || { echo "NOT HELD: $T"; exit 1; }
source $S/hold.sh; git -C $L add migrations services src tests 2>/dev/null; hold $T $WF $N ${TREE:0:7} "$U" "$(cat $O/summary $O/notes 2>/dev/null | sed 's/^[0-9]* //' | tr '\n' ';')"
