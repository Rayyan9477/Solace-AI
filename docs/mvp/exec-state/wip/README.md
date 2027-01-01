# Unfinished lanes, saved 2027-01-01 06:20 UTC

Each patch applies on the base commit named here plus the held patches of its stack (docs/mvp/exec-state/pending/), oldest first.

| Task | Workflow | Run | Worktree | When it is done | Patch | Base commit | Stack below it (oldest first) |
|---|---|---|---|---|---|---|---|
| JOIN of the final round | - | - | w4fix | joined: WS-13.F10, WS-03.F8, WS-03.F9, WS-08.F6, WS-05.F5, WS-14.F7, WS-17.F3, WS-11.F6, WS-09.F7, WS-06.F10, WS-09.F6, WS-15.F7, WS-13.F11, WS-01.F6, WS-11.F7, WS-12.F6, WS-04.F6, WS-12.F7, WS-03.F10, WS-03.F11, WS-13.F12; LANDED d105c7c | JOIN.patch (0 bytes) | 56ee923 | none |
| WS-12.F8 (final round) | task-lane-w3.js | wf_fd27dda8-662 | ws12f8 | LANDED 2026-12-31 with the release-gate fixes (w4fix 56ee923) | WS-12.F8.patch (337882 bytes) | 9d8b66e | none |
| WS-12.13 with the removal half of WS-03.15 | inline workflow | wf_ad7a5708-3c1 | w1213 | running since 2026-12-31 23:49 UTC; base 4fdd9fd; owner's word given | WS-12.13.patch (2672 bytes) | b398f8e | none |
| WS-13.F13 alert page keeps its answer | controller | - | race | done, to be joined with WS-12.13; patch keep/alert-page-fix.patch | WS-13.F13.patch (0 bytes) | e33fdcb | none |
