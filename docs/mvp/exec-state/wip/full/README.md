# Self-contained patches, saved 2026-12-28 23:10 UTC

Restore: `git worktree add --detach <dir> <base>`, then `git apply --index --binary <patch>` in it. No other patch is needed. A patch in this folder that the table does not name belongs to a lane that landed with W4 (514cabe) or before: never apply it.

| Worktree | Base (on the pushed branch) | Lines |
|---|---|---|
| ws12f6 | 6f7e8f812 | 6585 |
| ws13f11 | 46701e529 | 5289 |
| ws06f10 | fc6fe8556 | 14408 |
| w4fix | fc6fe8556 | 29828 |
| ws04f6 | fc6fe8556 | 21870 |
| ws15f7 | 26228fcf9 | 22505 |
| ws09f7 | 26228fcf9 | 26573 |
