#!/bin/bash
# lane-tree.sh <name>: a detached worktree of HEAD for one lane, sharing the venv
M=$(git -C "$(dirname "$0")" rev-parse --show-toplevel); D=${SOLACE_LANES:?set it to a scratch folder}/$1; mkdir -p "$(dirname "$D")"; cd $M
git worktree add -q --detach "$D" HEAD && ln -s $M/.venv "$D/.venv"; echo "$D"
