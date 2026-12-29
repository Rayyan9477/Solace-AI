# Self-contained patches, saved 2026-12-29 12:35 UTC

Restore: `git worktree add --detach <dir> <base>`, then `git apply --index --binary <patch>` in it. No other patch is needed. A patch in this folder that the table does not name belongs to a lane that landed with W4 (514cabe) or before: never apply it.

| Worktree | Base (on the pushed branch) | Lines |
|---|---|---|
| ws12f6 | 6f7e8f812 | 6592 |
| ws13f11 | 46701e529 | 5501 |
| w4fix | fc6fe8556 | 37355 |
| ws04f6 | fc6fe8556 | 22300 |
| ws15f7 | 26228fcf9 | 23119 |
| ws11f7 | 42ee52517 | 32310 |
| ws01f6 | e5cfad3c6 | 33195 |
