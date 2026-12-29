# Self-contained patches, saved 2026-12-29 15:50 UTC

Restore: `git worktree add --detach <dir> <base>`, then `git apply --index --binary <patch>` in it. No other patch is needed. A patch in this folder that the table does not name belongs to a lane that landed with W4 (514cabe) or before: never apply it.

| Worktree | Base (on the pushed branch) | Lines |
|---|---|---|
| ws12f6 | 6f7e8f812 | 6643 |
| w4fix | fc6fe8556 | 46555 |
| ws04f6 | fc6fe8556 | 22452 |
| ws11f7 | 42ee52517 | 32731 |
| ws13f12 | 152d63d1b | 40367 |
| ws03f10 | 152d63d1b | 43575 |
| ws03f11 | 152d63d1b | 43576 |
