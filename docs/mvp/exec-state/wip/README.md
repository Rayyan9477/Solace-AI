# Unfinished lanes, saved 2026-12-25 04:13 UTC

Each patch applies on the base commit named here plus the held patches of its stack (docs/mvp/exec-state/pending/), oldest first.

| Task | Workflow | Run | Worktree | When it is done | Patch | Base commit | Stack below it (oldest first) |
|---|---|---|---|---|---|---|---|
| WS-12.3 last recall round (LEXREV-1 to 15) | wjmwzktzb | wf_a9645806-82d | lexrev | land W1 step 2, then the live runs on w1final | WS-12.3-D.patch (194449 bytes) | 8d9a5a0 | none |
| W1 live runs (dev, strict, phrase recall) | - | - | w1final | after the final lexicon, on worktree w1final, under stack.lock | W1.patch (22264 bytes) | 7e7d06c | none |
| WS-15.9 redesign (removal marker in Redis) | wn8di0kcl | wf_823d12d8-217 | ws159m | join, hold W2; then WS-15.13, 15.14, 15.16 | WS-15.9.patch (214111 bytes) | ae518e1 | none |
| WS-16.8 and WS-16.9 (one run) | waf0twmk4 | wf_02ce1aad-c81 | ws168 | hold, W2; join with ws1610; next WS-16.13 with 16.14 | WS-16.8.patch (283818 bytes) | 6e93dec | none |
| W2 step 2 join | - | - | w2s2 | more patches (10.F1, 15.9, 15.10, 16.8, 11.10, 11.14), then a joint run and the landing | W2.patch (0 bytes) | 61e07e4 | none |
| WS-11.16 with WS-11.17 and WS-11.19 (one run) | wb3478nh9 | wf_dd831602-ba9 | ws1116 | join, hold W3; wire close_user into 11.18 | WS-11.16.patch (162113 bytes) | 7b657ef | none |
| WS-11.21 | wasay14qc | wf_0bda57ae-114 | ws1121 | join after 11.16 and 11.14, hold W3; then WS-15.23 | WS-11.21.patch (99791 bytes) | 146cb18 | none |
| W3 step 2 join | - | - | w3s3 | more patches (11.16, 11.21, 15.14, 15.15, 05.16 ...), then a joint run and the landing | W3.patch (0 bytes) | f02eab5 | none |
| WS-05.F4 | wxh2973wk | wf_818c0e94-4a8 | ws05f4 | join, hold W3; uses stack.lock | WS-05.F4.patch (29842 bytes) | 43062e5 | none |
| WS-08.15 with WS-12.14 (W4, early) | wgyunxmry | wf_da29810b-09a | ws0815 | hold, W4 | WS-08.15.patch (26458 bytes) | 43062e5 | none |
| WS-03.9 with WS-03.16 (W4, early) | wanktig6n | wf_179dae72-921 | ws0309 | hold, W4 | WS-03.9.patch (115100 bytes) | 43062e5 | none |
| WS-09.F5 | w4lqcq9hu | wf_7a43b2bf-b69 | ws09f5 | join, hold W3 | WS-09.F5.patch (13607 bytes) | 552b7ca | none |
