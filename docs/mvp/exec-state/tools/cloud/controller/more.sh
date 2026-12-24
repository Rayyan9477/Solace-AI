#!/bin/bash
# more.sh <worktree> <patch>...: go on with a stack on an existing worktree (see stack.sh)
H=/home/user/Solace-AI; W=/tmp/claude-0/s/817651089420/scratchpad/wt; cd $W/$1 || exit 1; shift
for p in "$@"; do f=$p; [ -f "$f" ] || f=$H/docs/mvp/exec-state/pending/$p.patch
  if git apply --index --3way --exclude='docs/mvp/*' "$f" > /tmp/claude-0/s/817651089420/scratchpad/more.log 2>&1; then git commit -qm "local stack: $(basename $p .patch) (held, not pushed)" && echo "ok $(basename $p)"; else echo "CONFLICT $p"; grep -vE "cleanly|Falling back|Performing" /tmp/claude-0/s/817651089420/scratchpad/more.log | head -8; exit 2; fi; done
