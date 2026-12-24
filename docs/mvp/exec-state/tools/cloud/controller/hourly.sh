#!/bin/bash
# hourly.sh <HHMM UTC> <subject>: wait, save the lanes, scan, commit, push
cd /home/user/Solace-AI; while [ $(date -u +%H%M) -lt $1 ]; do sleep 15; done; docs/mvp/exec-state/tools/cloud/controller/save-state.sh >/dev/null 2>&1; /tmp/claude-0/s/817651089420/scratchpad/w123/save-full.sh >/dev/null 2>&1; git add -u && git add CLAUDE.md docs src services tests && git reset -q docs/mvp/exec-state/snapshots
r=$(.venv/bin/python $(git ls-files | grep secret_scan.py | head -1) 2>&1 | tail -1); echo "$r"; case "$r" in *" 0 findings"*) ;; *) exit 1;; esac
git commit -qm "$2

Co-Authored-By: Claude Opus 5.6 <noreply@anthropic.com>
Claude-Session: https://claude.ai/code/session_0177uWz5vNVmD1AJbKVeYcSu" && for i in 1 2 3 4; do git push -q -u origin claude/sleepy-bell-1va8qc && break; sleep $((2**i)); done; git fetch -q origin claude/sleepy-bell-1va8qc; git log -1 --format='%h %cI'; [ "$(git rev-parse HEAD)" = "$(git rev-parse FETCH_HEAD)" ] && echo pushed; git show --stat HEAD | tail -1
left=$(git status --short | grep -v exec-state/snapshots); [ -z "$left" ] || echo "NOT IN THE COMMIT: $left"
