#!/bin/bash
# save-state.sh: copies what exists only on this machine into the repository, for the next commit:
# the controller's scripts, one patch per unfinished lane (docs/mvp/exec-state/wip/) and the list of lanes.
set -eu
R=/home/user/Solace-AI; S=/tmp/claude-0/s/817651089420/scratchpad/w123; W=/tmp/claude-0/s/817651089420/scratchpad/wt
T=$R/docs/mvp/exec-state/tools/cloud/controller; P=$R/docs/mvp/exec-state/wip; mkdir -p "$T" "$P"
for f in follow.sh errsum.py round.py round.sh qmerge.sh live.sh task-lane3.js task-lane-w2b.js task-lane-w3.js fix-lane.js check-hold.sh hold.sh land.sh lane-tree.sh save-state.sh record.py lane.py peek.py ready.py audit-held.py lanes.txt shard/shardplug.py shard/clinical.sh; do cp "$S/$f" "$T/"; done
find "$P" -maxdepth 1 -name 'WS-*.patch' -delete
{ echo "# Unfinished lanes, saved $(date -u +'%Y-%m-%d %H:%M') UTC"; echo
  echo "Each patch applies on the base commit named here plus the held patches of its stack (docs/mvp/exec-state/pending/), oldest first."; echo
  echo "| Task | Workflow | Run | Worktree | When it is done | Patch | Base commit | Stack below it (oldest first) |"; echo "|---|---|---|---|---|---|---|---|"
  while IFS='|' read -r task wf run wt then; do [ -n "$task" ] || continue
    L=$W/$wt; n=$(echo "$task" | cut -d' ' -f1); [ "$n" = WS-12.3 ] && n=WS-12.3-D
    I=$(mktemp -p /tmp/claude-0/s/817651089420/scratchpad); cp "$(git -C "$L" rev-parse --git-path index)" "$I"
    GIT_INDEX_FILE=$I git -C "$L" add -A -- . ':!docs/mvp/exec-state/ledger' ':!docs/mvp/exec-state/briefs' ':!docs/mvp/exec-state/snapshots' ':!docs/mvp/exec-state/pending' 2>/dev/null
    GIT_INDEX_FILE=$I git -C "$L" diff --cached --binary HEAD -- . ':!docs/mvp/exec-state/ledger' ':!docs/mvp/exec-state/briefs' ':!docs/mvp/exec-state/snapshots' ':!docs/mvp/exec-state/pending' > "$P/$n.patch"
    rm -f "${I:?}"
    base=$(git -C "$L" log --format='%h %s' -40 | grep -v -E ' local (stack|base)|^[0-9a-f]+ x$' | head -1 | cut -d' ' -f1)
    stack=$(git -C "$L" log --reverse --format=%s "$base..HEAD" | grep -E '^local' | sed -E 's/^local (stack|base)( base)?: //; s/ \(.*//' | paste -sd, | sed 's/,/, /g')
    echo "| $task | $wf | $run | $wt | $then | $n.patch ($(wc -c < "$P/$n.patch") bytes) | $base | ${stack:-none} |"
  done < "$S/lanes.txt"; } > "$P/README.md"
