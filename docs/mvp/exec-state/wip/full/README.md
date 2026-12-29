# Self-contained patches, saved 2026-12-29 21:15 UTC

Restore: `git worktree add --detach <dir> <base>`, then `git apply --index --binary <patch>` in it. No other patch is needed. A patch in this folder that the table does not name belongs to a lane that landed with W4 (514cabe) or before: never apply it.

| Worktree | Base (on the pushed branch) | Lines |
|---|---|---|
| w4fix | fc6fe8556 | 60418 |
| ws13f12 | 152d63d1b | 41382 |
| ws12f8 | 00e487094 | 44919 |
