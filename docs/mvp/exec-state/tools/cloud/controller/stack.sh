#!/bin/bash
# stack.sh <new worktree name> <base commit> <patch>...: a detached worktree with every held patch applied and committed in order.
# <patch>: a task name (its file in docs/mvp/exec-state/pending) or a path. Ledger files and reports that exist already are left out.
H=/home/user/Solace-AI; W=/tmp/claude-0/s/817651089420/scratchpad/wt; N=$1; B=$2; shift 2
cd $H && git worktree add -q --detach $W/$N $B && ln -s $H/.venv $W/$N/.venv && cd $W/$N || exit 1
for p in "$@"; do f=$p; [ -f "$f" ] || f=$H/docs/mvp/exec-state/pending/$p.patch; [ -f "$f" ] || { echo "no patch $p"; exit 1; }
  if git apply --index --3way --exclude='docs/mvp/*' "$f" > /tmp/claude-0/s/817651089420/scratchpad/stack.log 2>&1; then git commit -qm "local stack: $(basename $p .patch) (held, not pushed)" && echo "ok $(basename $p)"
  else echo "CONFLICT $p"; grep -vE "cleanly|Falling back|Performing" /tmp/claude-0/s/817651089420/scratchpad/stack.log | head -8; git status --short | grep -E "^(U|AA|.U)"; exit 2; fi; done
for f in reports; do cp --update=none $H/docs/mvp/exec-state/reports/*.md docs/mvp/exec-state/reports/; done; for f in ledger/progress.md ledger/handoffs.md briefs; do cp -r $H/docs/mvp/exec-state/$f docs/mvp/exec-state/$(dirname $f)/; done
