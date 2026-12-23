#!/bin/bash
# land.sh <task> <head_tree> <source root> <suites (space separated)> <file>...   Verifies and stages one lane's files; the caller commits.
# Files are taken from the lane's head tree. Refuses when the main tree holds foreign edits to them.
set -u; T=$1; HEAD_TREE=$2; SRC=$3; SUITES=$4; shift 4; M=$(git -C "$(dirname "$0")" rev-parse --show-toplevel); cd $M
export PYTHONPATH="$M:$M/src" ENVIRONMENT=test TELEMETRY_ENABLED=false
FILES=(); for f in "$@"; do f=${f#"$SRC/"}; f=${f#"$M/"}; FILES+=("$f"); done
for f in "${FILES[@]}"; do
  want=$(git rev-parse -q --verify "$HEAD_TREE:$f" || echo gone)
  if [ "$SRC" != "$M" ]; then
    if [ "$want" = gone ]; then echo "SKIP missing in head tree: $f"; continue; fi
    base=$(git rev-parse -q --verify "HEAD:$f" || echo none); have=$( [ -f "$f" ] && git hash-object "$f" || echo none)
    lanebase=$(git -C "$SRC" rev-parse -q --verify "HEAD:$f" || echo none)
    if [ "$have" != "$base" ]; then echo "FOREIGN EDIT in main tree: $f"; exit 3; fi
    if [ "$base" != "$lanebase" ]; then echo "MOVED since the lane started: $f"; exit 4; fi
    mkdir -p "$(dirname "$f")"; git cat-file blob "$want" > "$f"
  else
    have=$( [ -f "$f" ] && git hash-object "$f" || echo gone); [ "$have" = "$want" ] || { echo "CHANGED since the head tree: $f"; exit 5; }
  fi
done
# Every test file runs; big suites are split into shards by file, at most four pytest processes at once.
shard() { r=""; case $1 in tests/realinfra*|tests/migrations*) r="SOLACE_REQUIRE_REALINFRA=1";; esac
  echo "$1 [$(echo $2 | wc -w) files]: $(env $r .venv/bin/python -m pytest $2 -o addopts= -p no:logging -p no:cacheprovider -q --tb=short 2>&1 | grep -E '^(FAILED|ERROR)|[0-9]+ (passed|failed)|no tests ran' | cut -c1-200 | tail -20)"; }
export -f shard
for s in $SUITES; do case $s in tests/integration|tests/migrations|tests/clinical|tests/build|services/user-service/tests|services/safety_service/tests|tests/solace_infrastructure|tests/solace_testing) n=3;; *) n=1;; esac
  if [ $n = 1 ]; then printf '%s\t%s\n' "$s" "$s"; else for i in $(seq 0 $((n-1))); do printf '%s\t%s\n' "$s" "$(find $s -name 'test_*.py' -printf '%s %p\n' | sort -rn | awk -v n=$n -v i=$i '(NR-1)%n==i{printf "%s ",$2}')"; done; fi; done | xargs -P 4 -d '\n' -I{} bash -c 'IFS=$(printf "\t"); set -- $1; unset IFS; shard "$1" "$2"' _ {}
git add -- "${FILES[@]}"; git diff --cached --stat
