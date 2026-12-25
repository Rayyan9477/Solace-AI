# Unfinished lanes, saved 2026-12-25 01:10 UTC

Each patch applies on the base commit named here plus the held patches of its stack (docs/mvp/exec-state/pending/), oldest first.

| Task | Workflow | Run | Worktree | When it is done | Patch | Base commit | Stack below it (oldest first) |
|---|---|---|---|---|---|---|---|
| WS-12.3 final lane (D and E joined, 22 points) | w06la9785 | wf_dd8e2e45-283 | lexfin | land W1 step 2, then the live runs on w1final | WS-12.3-D.patch (272855 bytes) | b0f56ab | none |
| W1 live runs (dev, strict, phrase recall) | - | - | w1final | after the final lexicon, on worktree w1final, under stack.lock | W1.patch (22264 bytes) | 7e7d06c | none |
| WS-15.9 redesign (removal marker in Redis) | wn8di0kcl | wf_823d12d8-217 | ws159m | join, hold W2; then WS-15.13, 15.14, 15.16 | WS-15.9.patch (195869 bytes) | ae518e1 | none |
| WS-16.8 and WS-16.9 (one run) | waf0twmk4 | wf_02ce1aad-c81 | ws168 | hold, W2; join with ws1610; next WS-16.13 with 16.14 | WS-16.8.patch (256689 bytes) | 6e93dec | none |
| WS-05.16 | wu9omt1yg | wf_166e6c99-a61 | ws0516 | hold, W3; uses stack.lock | WS-05.16.patch (74728 bytes) | 251586a | none |
| WS-11.14 with WS-11.F2 (crisis budget from arrival) | w0kxzx7lr | wf_04867585-38a | ws1114 | join after 11.12, hold W2 | WS-11.14.patch (102197 bytes) | 4d472b2 | none |
| W2 step 2 join | - | - | w2s2 | more patches (10.F1, 15.9, 15.10, 16.8, 11.10, 11.14), then a joint run and the landing | W2.patch (0 bytes) | 41915c8 | none |
| WS-11.10 | wwwybscpv | wf_6478b165-aee | ws1110 | hold, W2; next 16.12, 11.13, 11.15 | WS-11.10.patch (137316 bytes) | 86ca355 | WS-17.17 with 17.18 |
| WS-11.16 with WS-11.17 and WS-11.19 (one run) | wb3478nh9 | wf_dd831602-ba9 | ws1116 | join, hold W3; wire close_user into 11.18 | WS-11.16.patch (154636 bytes) | 7b657ef | none |
| WS-11.21 | wasay14qc | wf_0bda57ae-114 | ws1121 | join after 11.16 and 11.14, hold W3; then WS-15.23 | WS-11.21.patch (76969 bytes) | 146cb18 | none |
| WS-15.14 | wgmxdg4zr | wf_325d8d38-390 | ws1514 | join after 15.9, hold W3 | WS-15.14.patch (27894 bytes) | 41915c8 | none |
| WS-15.15 with WS-15.23 (one run) | wxl8cif05 | wf_da3126c2-8ae | ws1515 | join, hold W3 | WS-15.15.patch (58195 bytes) | 41915c8 | none |
| W3 step 2 join | - | - | w3s2 | more patches (11.16, 11.21, 15.14, 15.15, 05.16 ...), then a joint run and the landing | W3.patch (0 bytes) | 251586a | none |
