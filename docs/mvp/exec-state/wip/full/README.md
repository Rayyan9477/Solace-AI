# Self-contained patches, saved 2026-12-27 19:30 UTC

Restore: `git worktree add --detach <dir> <base>`, then `git apply --index --binary <patch>` in it. No other patch is needed. A patch in this folder that the table does not name belongs to a lane that landed with W4 (514cabe) or before: never apply it.

| Worktree | Base (on the pushed branch) | Lines |
|---|---|---|
| ws03f8 | 05d9c47f9 | 2336 |
| ws03f9 | 05d9c47f9 | 4331 |
