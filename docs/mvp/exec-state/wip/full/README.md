# Self-contained patches, saved 2026-12-28 19:20 UTC

Restore: `git worktree add --detach <dir> <base>`, then `git apply --index --binary <patch>` in it. No other patch is needed. A patch in this folder that the table does not name belongs to a lane that landed with W4 (514cabe) or before: never apply it.

| Worktree | Base (on the pushed branch) | Lines |
|---|---|---|
| ws12f6 | 6f7e8f812 | 6566 |
| ws11f6 | 6f7e8f812 | 9164 |
| ws13f11 | 46701e529 | 4912 |
| ws06f10 | fc6fe8556 | 14395 |
| ws17f3 | fc6fe8556 | 15798 |
| w4fix | fc6fe8556 | 25111 |
| ws04f6 | fc6fe8556 | 21856 |
