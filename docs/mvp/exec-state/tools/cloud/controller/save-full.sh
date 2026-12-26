#!/bin/bash
# save-full.sh: one self-contained patch per worktree (docs/mvp/exec-state/wip/full/<worktree>.patch): everything in it, its local
# commits too, as a diff against the tip of the pushed branch, so that what has landed is not stored again. No stack is needed to restore it.
H=/home/user/Solace-AI; P=/tmp/claude-0/s/817651089420/scratchpad; W=$P/wt; F=$H/docs/mvp/exec-state/wip/full; mkdir -p "$F"; cp "$F/README.md" "$F/README.old"  # a lane keeps its base, so that a landing does not rewrite every patch
[ $# -gt 0 ] || set -- $(cut -d"|" -f4 $P/w123/lanes.txt | grep -vE "^(w1final|w3final)$")
X=(':!docs/mvp/exec-state/ledger' ':!docs/mvp/exec-state/briefs' ':!docs/mvp/exec-state/snapshots' ':!docs/mvp/exec-state/pending' ':!docs/mvp/exec-state/wip' ':!docs/mvp/exec-state/tools' ':!docs/mvp/exec-state/plan' ':!docs/mvp/exec-state/HANDOVER.md' ':!docs/mvp/*.md' ':!.venv')
{ echo "# Self-contained patches, saved $(date -u +'%Y-%m-%d %H:%M') UTC"; echo; echo 'Restore: `git worktree add --detach <dir> <base>`, then `git apply --index --binary <patch>` in it. No other patch is needed.'; echo; echo "| Worktree | Base (on the pushed branch) | Lines |"; echo "|---|---|---|"
for w in "$@"; do L=$W/$w; b=$(sed -n "s/^| $w | \([0-9a-f]*\) |.*/\1/p" "$F/README.old"); [ -n "$b" ] && b=$(git -C "$L" rev-parse "$b") || b=$(git -C "$L" rev-parse origin/claude/sleepy-bell-1va8qc); I=$(mktemp -p "$P"); cp "$(git -C "$L" rev-parse --git-path index)" "$I"
  GIT_INDEX_FILE=$I git -C "$L" add -A -- . "${X[@]}" 2>/dev/null; GIT_INDEX_FILE=$I git -C "$L" diff --cached --binary "$b" -- . "${X[@]}" > "$F/$w.patch"; rm -f "${I:?}"; echo "| $w | ${b:0:9} | $(wc -l < "$F/$w.patch") |"; done; } > "$F/README.md"; rm -f "${F:?}/README.old"
