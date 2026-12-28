#!/bin/bash
# groups.sh <worktree> <name> <group>...: the test groups of a join that was made by hand, 3 at once ("R:" real infrastructure)
P=/tmp/claude-0/s/817651089420/scratchpad; W=$P/wt/$1; K=$2; shift 2; exec 9> $P/w123/merge.lock; flock 9
sed -n '/^cd \$W; \[ -n/,$p' $P/w123/qmerge.sh > $P/d/groups-body.sh; . $P/d/groups-body.sh
