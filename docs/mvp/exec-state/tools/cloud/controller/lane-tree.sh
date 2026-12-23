#!/bin/bash
# lane-tree.sh <name>: a detached worktree of HEAD for one lane, sharing the venv
D=/tmp/claude-0/s/817651089420/scratchpad/wt/$1; mkdir -p "$(dirname "$D")"; cd /home/user/Solace-AI
git worktree add -q --detach "$D" HEAD && ln -s /home/user/Solace-AI/.venv "$D/.venv"; echo "$D"
