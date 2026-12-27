# Self-contained patches, saved 2026-12-27 09:55 UTC

Restore: `git worktree add --detach <dir> <base>`, then `git apply --index --binary <patch>` in it. No other patch is needed. A patch in this folder that the table does not name belongs to a lane that landed with W4 (514cabe) or before: never apply it.

| Worktree | Base (on the pushed branch) | Lines |
|---|---|---|
| ws12f5 | 223ab0991 | 25903 |
| ws03f7 | 02416cb71 | 4175 |
| ws13f9 | 02416cb71 | 2052 |
| ws15f5 | 02416cb71 | 3234 |
| ws18f2 | 02416cb71 | 1538 |
