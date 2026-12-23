#!/bin/bash
# clinical.sh <tree> <out dir> [n=4] [extra pytest args]: every test of tests/clinical in n parts at once, then the timing cases alone.
cd "$1" || exit 2; O=$2; N=${3:-4}; shift; shift; shift; mkdir -p "$O"; rm -f "$O"/part*.txt "$O"/timing.txt
export PYTHONPATH="$PWD:$PWD/src:/tmp/claude-0/s/817651089420/scratchpad/w123/shard" ENVIRONMENT=test TELEMETRY_ENABLED=false
for i in $(seq 0 $((N-1))); do SHARD=$i/$N .venv/bin/python -m pytest tests/clinical -p shardplug -o addopts= -p no:logging -p no:cacheprovider -q --tb=short --durations=8 "$@" > "$O/part$i.txt" 2>&1 & done; wait
grep -hE "^SHARD|^(FAILED|ERROR)|[0-9]+ passed|[0-9]+ failed" "$O"/part*.txt | cut -c1-220
.venv/bin/python -m pytest $(grep -hE "^FAILED" "$O"/part*.txt | sed 's/^FAILED //; s/ - .*//' | grep -iE "slow|fast|time|quick|linear" | head -20 | tr '\n' ' ') -o addopts= -p no:logging -p no:cacheprovider -q --tb=short > "$O/timing.txt" 2>&1 < /dev/null
grep -qhE "^FAILED.*(slow|fast|time|quick|linear)" "$O"/part*.txt && { echo "timing cases again, alone:"; tail -3 "$O/timing.txt"; }
