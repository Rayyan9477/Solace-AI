#!/bin/bash
# newlane.sh <task id> <worktree> [base]: brief from its findings, a worktree on the base with the notes of the round, a row in lanes.txt
P=/tmp/claude-0/s/817651089420/scratchpad; cd /home/user/Solace-AI; t=$1; w=$2; W=$P/wt/$w; [ -f docs/mvp/exec-state/briefs/$t-brief.md ] && [ -n "$KEEP" ] || python3 $P/w123/mkfinal.py $t || exit 1
git worktree add -q --detach $W ${3:-HEAD} || exit 1; ln -s $P/venvs/w4 $W/.venv; cp docs/mvp/exec-state/briefs/$t-brief.md $W/docs/mvp/exec-state/briefs/; mkdir -p $W/docs/mvp/exec-state/reviews/final-round; cp docs/mvp/exec-state/reviews/final-round/* $W/docs/mvp/exec-state/reviews/final-round/; cp docs/mvp/exec-state/ledger/*.md $W/docs/mvp/exec-state/ledger/
git -C $W add docs/mvp; git -C $W commit -qm "lane base: $t"; echo "$w $(git -C $W log --oneline -1)"; echo "$t (final round)|see run|see run|$w|running; base $(git rev-parse --short ${3:-HEAD})" >> $P/w123/lanes.txt
