# Self-contained patches, saved 2026-12-29 16:55 UTC

Restore: `git worktree add --detach <dir> <base>`, then `git apply --index --binary <patch>` in it. No other patch is needed. A patch in this folder that the table does not name belongs to a lane that landed with W4 (514cabe) or before: never apply it.

| Worktree | Base (on the pushed branch) | Lines |
|---|---|---|
| ws12f6 | 6f7e8f812 | 6643 |
| w4fix | fc6fe8556 | 49268 |
| ws04f6 | fc6fe8556 | 22604 |
| ws13f12 | 152d63d1b | 40367 |
| ws03f10 | 152d63d1b | 44998 |
| ws03f11 | 152d63d1b | 44632 |
