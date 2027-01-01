# Self-contained patches, saved 2027-01-01 01:56 UTC

Restore: `git worktree add --detach <dir> <base>`, then `git apply --index --binary <patch>` in it. No other patch is needed. A patch in this folder that the table does not name belongs to a lane that landed with W4 (514cabe) or before: never apply it.

| Worktree | Base (on the pushed branch) | Lines |
|---|---|---|
| w4fix | fc6fe8556 | 66250 |
| ws12f8 | 00e487094 | 46250 |
| w1213 | 4fdd9fddc | 12323 |
| race | e33fdcbce | 0 |
