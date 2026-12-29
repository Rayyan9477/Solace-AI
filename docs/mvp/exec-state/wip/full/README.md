# Self-contained patches, saved 2026-12-29 20:10 UTC

Restore: `git worktree add --detach <dir> <base>`, then `git apply --index --binary <patch>` in it. No other patch is needed. A patch in this folder that the table does not name belongs to a lane that landed with W4 (514cabe) or before: never apply it.

| Worktree | Base (on the pushed branch) | Lines |
|---|---|---|
| w4fix | fc6fe8556 | 53627 |
| ws13f12 | 152d63d1b | 41162 |
| ws03f11 | 152d63d1b | 44911 |
| ws12f8 | 00e487094 | 44897 |
| w4next | 00e487094 | 61428 |
